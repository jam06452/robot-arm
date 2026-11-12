"""Closed-loop RGB + proprioception PPO. No demonstrations, IK or motion phases.

Architecture (fast version)
  * Every worker process owns one MuJoCo environment AND a CPU copy of the policy, and runs its own
    full rollout (batch-1 inference, no per-step IPC). Samples go straight into shared memory.
  * The learner publishes weights into shared memory; workers copy them at the start of a rollout.
  * With --overlap, workers collect rollout k+1 (weights from update k-1) while the learner trains on
    rollout k, so CPU simulation and GPU/MPS learning run at the same time (one update of staleness;
    PPO's stored behaviour log-probs keep the ratio correct).
"""
import argparse
import inspect
import math
import os
import re
import subprocess
import sys
import time
from multiprocessing import shared_memory
from multiprocessing.connection import wait as wait_connections
from pathlib import Path

import numpy as np
import mujoco
import torch
from torch import nn
from torch.distributions import Distribution, Normal

ROOT = Path(__file__).resolve().parent.parent
ACTIONS = 6
PROPRIO = 3 * ACTIONS
Distribution.set_default_validate_args(False)  # argument validation costs time on every call


# ----------------------------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------------------------
def apply_physics(model, timestep=None, fast=False):
    """Optional speed/accuracy trade-offs. Both are opt-in because they change the dynamics."""
    if timestep:
        model.opt.timestep = timestep
    if fast:
        model.opt.iterations = min(model.opt.iterations, 20)
        model.opt.ls_iterations = min(model.opt.ls_iterations, 10)
        model.opt.noslip_iterations = 0


def hull_vertices(model, mesh):
    """Vertices of the mesh's convex hull (same xy extremes as the full mesh, far fewer points)."""
    first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    vertices = model.mesh_vert[first:first + count].copy()
    try:
        address = int(model.mesh_graphadr[mesh])
        if address < 0:
            return vertices
        graph = model.mesh_graph
        n = int(graph[address])
        ids = np.asarray(graph[address + 2 + n:address + 2 + 2 * n], dtype=np.int64)
        if n < 4 or ids.min() < 0 or ids.max() >= count:
            return vertices
        hull = vertices[ids]
        # Sanity check: the hull must have the same bounding box as the full vertex set.
        if np.allclose(hull.min(0), vertices.min(0)) and np.allclose(hull.max(0), vertices.max(0)):
            return hull
    except Exception:
        pass
    return vertices


class Environment:
    """Observations are (HWC uint8 frame, float32 proprio). Both arrays are reused between calls."""

    def __init__(self, seed=0, horizon=400, render_quality="fast", size=64, physics=None):
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
        physics = physics or {}
        apply_physics(self.model, physics.get('timestep'), physics.get('fast', False))
        self.data = mujoco.MjData(self.model)
        self.size = size
        self.model.vis.global_.offwidth = size
        self.model.vis.global_.offheight = size
        if render_quality == 'fast':
            self.model.vis.quality.offsamples = 0
        self.renderer = mujoco.Renderer(self.model, size, size)
        if render_quality == 'fast':
            for name in ('mjRND_SHADOW', 'mjRND_REFLECTION', 'mjRND_SKYBOX', 'mjRND_FOG', 'mjRND_HAZE'):
                flag = getattr(mujoco.mjtRndFlag, name, None)
                if flag is not None:
                    self.renderer.scene.flags[flag] = False
        self.render_out = 'out' in inspect.signature(mujoco.Renderer.render).parameters
        self.camera = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, 'overhead')
        self.frame = np.zeros((size, size, 3), np.uint8)
        self.proprio = np.zeros(PROPRIO, np.float32)

        joints = self.model.actuator_trnid[:, 0]
        self.qa = self.model.jnt_qposadr[joints]
        self.va = self.model.jnt_dofadr[joints]
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.scale = 2 / (self.high - self.low)
        self.frame_skip = max(1, round(.05 / self.model.opt.timestep))
        self.horizon = horizon
        self.object_q = int(self.model.joint('table_free').qposadr[0])
        self.object_v = int(self.model.joint('table_free').dofadr[0])
        mesh = int(self.model.geom('table').dataid[0])
        self.vertices = hull_vertices(self.model, mesh)

        # Cached views: the string lookups are surprisingly expensive when done every step.
        self.obj = self.data.body('table_object')
        self.table = self.data.geom('table')
        self.jaw1 = self.data.geom('fixed_jaw_sph_tip1')
        self.jaw2 = self.data.geom('moving_jaw_sph_tip1')
        self.target_site = self.model.site('placement_target')
        self.table_geom = self.model.geom('table').id
        self.non_world_geom = self.model.geom_bodyid != 0
        self.lift_offset = np.array([0., 0., .016])
        self.target = np.zeros(2)

    def observe(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        if self.render_out:
            self.renderer.render(out=self.frame)
        else:
            self.frame[:] = self.renderer.render()
        d, p = self.data, self.proprio
        p[:ACTIONS] = (d.qpos[self.qa] - self.low) * self.scale - 1
        p[ACTIONS:2 * ACTIONS] = d.qvel[self.va]
        p[2 * ACTIONS:] = (d.ctrl - self.low) * self.scale - 1
        return self.frame, p

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Initial conditions only; no commanded startup motion.
        pose = np.array([-1.5, -.5, .5, .5, 0., 1.])
        self.data.qpos[self.qa] = pose
        self.data.ctrl[:] = pose
        while True:
            start, self.target = self.rng.uniform([.19, -.13], [.28, .13], (2, 2))
            if np.linalg.norm(start - self.target) > .10:
                break
        yaw = self.rng.uniform(-np.pi, np.pi)
        self.data.qpos[self.object_q:self.object_q + 2] = start
        self.data.qpos[self.object_q + 3:self.object_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.target_site.pos[:2] = self.target
        mujoco.mj_forward(self.model, self.data)
        self.steps = self.stable = 0
        self.lifted = False
        self.previous_potential = self.potential()
        return self.observe()

    def potential(self):
        hand = (self.jaw1.xpos + self.jaw2.xpos) / 2
        obj = self.obj.xpos
        to_object = hand - (obj + self.lift_offset)
        to_target = obj[:2] - self.target
        reach = math.exp(-20 * math.sqrt(to_object @ to_object))
        lift = min(max(obj[2] / .06, 0.), 1.)
        near = math.exp(-15 * math.sqrt(to_target @ to_target))
        return reach + lift + 2 * near

    def step(self, raw_action):
        """Advance physics only. Returns (reward, done, success); call observe() or reset() after."""
        d = self.data
        # Bounded target increments, identical semantics for arm and gripper.
        np.clip(d.ctrl + .10 * np.tanh(raw_action), self.low, self.high, out=d.ctrl)
        mujoco.mj_step(self.model, d, nstep=self.frame_skip)
        self.steps += 1
        if not math.isfinite(float(d.qpos.sum()) + float(d.qvel.sum())):
            raise RuntimeError('Non-finite physics state')
        obj = self.obj
        if obj.xpos[2] > .05:
            self.lifted = True
        placed = False
        # Cheapest tests first; the expensive ones only run when everything before them passed.
        if (self.lifted and obj.xmat[8] > .98 and abs(obj.xpos[2]) < .003
                and np.linalg.norm(d.qvel[self.object_v:self.object_v + 6]) < .01):
            R = self.table.xmat.reshape(3, 3)
            xy = self.vertices @ R[:2].T + self.table.xpos[:2]
            if np.abs(xy - self.target).max() <= .04:
                c = d.contact
                geom1, geom2 = c.geom1, c.geom2
                mask = (geom1 == self.table_geom) | (geom2 == self.table_geom)
                other = np.where(geom1[mask] == self.table_geom, geom2[mask], geom1[mask])
                placed = not bool(self.non_world_geom[other].any())
        self.stable = self.stable + 1 if placed else 0
        success = self.stable >= 10
        potential = self.potential()
        reward = .99 * potential - self.previous_potential - .001 + 20 * success
        self.previous_potential = potential
        # Fixed-horizon episodes are terminal task failures, not rollout truncations.
        done = success or self.steps >= self.horizon
        return float(reward), bool(done), bool(success)

    def close(self):
        self.renderer.close()


# ----------------------------------------------------------------------------------------------
# Shared memory
# ----------------------------------------------------------------------------------------------
class SharedArrays:
    """Named numpy views over a single POSIX shared-memory block."""

    def __init__(self, spec, name=None):
        self.layout, offset = {}, 0
        for key, (dtype, shape) in spec.items():
            dtype = np.dtype(dtype)
            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            self.layout[key] = (dtype, tuple(shape), offset)
            offset += (nbytes + 63) // 64 * 64
        self.owner = name is None
        if self.owner:
            self.shm = shared_memory.SharedMemory(create=True, size=max(offset, 64))
        else:
            try:
                self.shm = shared_memory.SharedMemory(name=name, track=False)  # Python 3.13+
            except TypeError:
                self.shm = shared_memory.SharedMemory(name=name)
        self.name = self.shm.name
        self.arrays = {key: np.ndarray(shape, dtype, buffer=self.shm.buf, offset=off)
                       for key, (dtype, shape, off) in self.layout.items()}

    def __getitem__(self, key):
        return self.arrays[key]

    def close(self):
        self.arrays.clear()
        try:
            self.shm.close()
        except BufferError:
            pass  # a view is still alive; the mapping is released at process exit
        if self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


def rollout_spec(slots, envs, steps, size, parameter_count, snapshot_size):
    return {
        'images': (np.uint8, (slots, envs, steps, size, size, 3)),
        'proprio': (np.float32, (slots, envs, steps, PROPRIO)),
        'actions': (np.float32, (slots, envs, steps, ACTIONS)),
        'logp': (np.float32, (slots, envs, steps)),
        'values': (np.float32, (slots, envs, steps)),
        'rewards': (np.float32, (slots, envs, steps)),
        'dones': (np.bool_, (slots, envs, steps)),
        'bootstrap': (np.float32, (slots, envs)),
        'stats': (np.float64, (slots, envs, 2)),  # episodes, successes
        'weights': (np.float32, (parameter_count,)),
        'snapshot': (np.float64, (max(snapshot_size, 1),)),
    }


# ----------------------------------------------------------------------------------------------
# Policy
# ----------------------------------------------------------------------------------------------
class Policy(nn.Module):
    def __init__(self, size=64):
        super().__init__()
        side = size
        for kernel in (5, 3, 3):
            side = (side - kernel) // 2 + 1
        if side < 1:
            raise ValueError(f'--image-size {size} is too small for the convolution stack')
        self.vision = nn.Sequential(nn.Conv2d(3, 16, 5, 2), nn.ReLU(),
                                    nn.Conv2d(16, 32, 3, 2), nn.ReLU(),
                                    nn.Conv2d(32, 32, 3, 2), nn.ReLU(), nn.Flatten())
        self.trunk = nn.Sequential(nn.Linear(32 * side * side + PROPRIO, 128), nn.Tanh())
        self.actor = nn.Linear(128, ACTIONS)
        self.critic = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((ACTIONS,), -.5))
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, rgb, proprio):
        """rgb: uint8 [N, H, W, 3]; proprio: float32 [N, PROPRIO]."""
        image = rgb.permute(0, 3, 1, 2).float().contiguous() / 255
        features = self.trunk(torch.cat([self.vision(image), proprio], dim=-1))
        return Normal(self.actor(features), self.log_std.clamp(-5, 1).exp()), self.critic(features).squeeze(-1)


def generalized_advantages(rewards, dones, values, bootstrap):
    """Numpy [E, T] arrays; never propagates across environments or terminals."""
    advantages = np.zeros_like(values)
    gae = np.zeros_like(bootstrap)
    next_value = bootstrap
    for t in reversed(range(rewards.shape[1])):
        mask = 1. - dones[:, t].astype(np.float32)
        delta = rewards[:, t] + .99 * next_value * mask - values[:, t]
        gae = delta + .99 * .95 * mask * gae
        advantages[:, t] = gae
        next_value = values[:, t]
    return advantages


# ----------------------------------------------------------------------------------------------
# Rollout workers
# ----------------------------------------------------------------------------------------------
def rollout_worker(connection, index, shm_name, spec, config):
    """Owns MuJoCo, graphics state and a CPU policy copy inside a spawned process."""
    env = shared = None
    try:
        torch.set_num_threads(1)
        torch.manual_seed(config['seed'] + 1000 + index)
        shared = SharedArrays(spec, shm_name)
        env = Environment(config['seed'] + index, config['horizon'], config['quality'],
                          config['size'], config['physics'])
        net = Policy(config['size'])
        params = list(net.parameters())
        weights = torch.from_numpy(shared['weights'])
        steps = config['steps']
        nq, nv, nu = env.model.nq, env.model.nv, env.model.nu
        snapshot = shared['snapshot'] if (config['watch'] and index == 0) else None
        frame, proprio = env.reset()
        while True:
            command, slot = connection.recv()
            if command == 'close':
                break
            if command != 'collect':
                raise ValueError(f'Unknown worker command: {command}')
            with torch.no_grad():
                offset = 0
                for p in params:
                    n = p.numel()
                    p.copy_(weights[offset:offset + n].view_as(p))
                    offset += n
            images, props = shared['images'][slot, index], shared['proprio'][slot, index]
            actions, logp = shared['actions'][slot, index], shared['logp'][slot, index]
            values, rewards = shared['values'][slot, index], shared['rewards'][slot, index]
            dones = shared['dones'][slot, index]
            episodes = wins = 0
            with torch.inference_mode():
                for t in range(steps):
                    images[t] = frame
                    props[t] = proprio
                    dist, value = net(torch.from_numpy(frame)[None], torch.from_numpy(proprio)[None])
                    action = dist.sample()
                    logp[t] = dist.log_prob(action).sum(-1).item()
                    values[t] = value.item()
                    raw = action[0].numpy()
                    actions[t] = raw
                    reward, done, success = env.step(raw)
                    rewards[t] = reward
                    dones[t] = done
                    if done:
                        episodes += 1
                        wins += success
                        frame, proprio = env.reset()  # renders once; no wasted terminal render
                    else:
                        frame, proprio = env.observe()
                    if snapshot is not None:
                        d = env.data
                        snapshot[:nq] = d.qpos
                        snapshot[nq:nq + nv] = d.qvel
                        snapshot[nq + nv:nq + nv + nu] = d.ctrl
                        snapshot[nq + nv + nu] = d.time
                        snapshot[nq + nv + nu + 1:nq + nv + nu + 3] = env.target
                        snapshot[nq + nv + nu + 3] = 1.
                _, boot = net(torch.from_numpy(frame)[None], torch.from_numpy(proprio)[None])
                shared['bootstrap'][slot, index] = boot.item()
            shared['stats'][slot, index] = (episodes, wins)
            connection.send(('ok', None))
    except EOFError:
        pass
    except BaseException:
        import traceback
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            env.close()
        if shared is not None:
            weights = None
            shared.close()
        connection.close()


class RolloutWorkers:
    def __init__(self, count, spec, config):
        import multiprocessing as mp
        self.shared = SharedArrays(spec)
        self.connections, self.processes, self.pending = [], [], set()
        context = mp.get_context('spawn')  # Never fork an initialized Metal/OpenGL runtime.
        try:
            for index in range(count):
                parent, child = context.Pipe()
                process = context.Process(target=rollout_worker, daemon=True,
                                          args=(child, index, self.shared.name, spec, config))
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except BaseException:
            self.close()
            raise

    def start(self, slot):
        for connection in self.connections:
            connection.send(('collect', slot))
        self.pending = set(range(len(self.connections)))

    def wait(self, pump=None, timeout=600):
        """Block until every worker finished its rollout; call pump() (viewer refresh) while waiting."""
        lookup = {id(c): i for i, c in enumerate(self.connections)}
        last_progress = time.monotonic()
        while self.pending:
            ready = wait_connections([self.connections[i] for i in self.pending],
                                     timeout=0.02 if pump else 0.5)
            for connection in ready:
                try:
                    status, result = connection.recv()
                except EOFError as error:
                    raise RuntimeError('MuJoCo worker exited unexpectedly') from error
                if status != 'ok':
                    raise RuntimeError(f'MuJoCo worker failed:\n{result}')
                self.pending.discard(lookup[id(connection)])
                last_progress = time.monotonic()
            if pump:
                pump()
            if not ready and time.monotonic() - last_progress > timeout:
                raise RuntimeError(f'MuJoCo workers made no progress for {timeout} seconds')

    def close(self):
        for connection in self.connections:
            try:
                connection.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        deadline = time.monotonic() + 5
        for process in self.processes:
            process.join(max(0, deadline - time.monotonic()))
            if process.is_alive():
                process.terminate()
                process.join(2)
        for connection in self.connections:
            connection.close()
        self.shared.close()


class TrainingViewer:
    """Read-only mirror of worker zero's shared snapshot, never a second policy rollout."""

    def __init__(self):
        import mujoco.viewer
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
        self.data = mujoco.MjData(self.model)
        self.sizes = (self.model.nq, self.model.nv, self.model.nu)
        self.snapshot_size = sum(self.sizes) + 4  # + time, target xy, valid flag
        self.handle = mujoco.viewer.launch_passive(self.model, self.data)
        with self.handle.lock():
            self.handle.cam.lookat[:] = [.20, 0., .08]
            self.handle.cam.distance = .65
            self.handle.cam.azimuth = 135
            self.handle.cam.elevation = -30
        self.last_frame = 0.

    def update(self, snapshot):
        if not self.handle.is_running() or time.monotonic() - self.last_frame < 1 / 30:
            return
        nq, nv, nu = self.sizes
        if snapshot[nq + nv + nu + 3] != 1.:
            return
        with self.handle.lock():
            self.data.qpos[:] = snapshot[:nq]
            self.data.qvel[:] = snapshot[nq:nq + nv]
            self.data.ctrl[:] = snapshot[nq + nv:nq + nv + nu]
            self.data.time = snapshot[nq + nv + nu]
            self.model.site('placement_target').pos[:2] = snapshot[nq + nv + nu + 1:nq + nv + nu + 3]
            mujoco.mj_forward(self.model, self.data)
        self.handle.sync()
        self.last_frame = time.monotonic()

    def close(self):
        self.handle.close()


# ----------------------------------------------------------------------------------------------
# Memory budget (keeps the whole run in RAM, no swap)
# ----------------------------------------------------------------------------------------------
def available_memory():
    """Bytes of RAM that can be used without evicting others (None if unknown)."""
    try:
        if sys.platform == 'darwin':
            out = subprocess.run(['vm_stat'], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r'page size of (\d+) bytes', out).group(1))
            pages = sum(int(m.group(1)) for key in ('Pages free', 'Pages inactive', 'Pages speculative')
                        if (m := re.search(rf'{key}:\s+(\d+)', out)))
            return pages * page
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def total_memory():
    try:
        if sys.platform == 'darwin':
            return int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True,
                                      timeout=5).stdout)
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def process_rss_mb(pid):
    try:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip()) / 1024
    except Exception:
        return None


def swap_used_mb():
    try:
        if sys.platform == 'darwin':
            out = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True, timeout=5).stdout
            return float(re.search(r'used = ([\d.]+)M', out).group(1))
        info = {}
        with open('/proc/meminfo') as f:
            for line in f:
                key, value = line.split(':')
                info[key] = int(value.split()[0])
        return (info['SwapTotal'] - info['SwapFree']) / 1024
    except Exception:
        return None


def fit_envs(args, size, slots):
    """Largest worker count whose estimated footprint fits the budget (never below 1)."""
    available, total = available_memory(), total_memory()
    if args.memory_budget_gb is not None:
        budget = args.memory_budget_gb * 2 ** 30
    elif available is not None and total is not None:
        # 60% of physical RAM (~9.6 GB on a 16 GB Mac) leaves room for macOS; also never plan on more than
        # 70% of what is free right now.
        budget = min(.6 * total, .7 * available)
    else:
        return args.envs
    image = size * size * 3
    per_env = (args.worker_memory_mb * 2 ** 20            # worker process: torch + MuJoCo + GL context
               + slots * args.steps * (image + 128)        # shared rollout slots
               + args.steps * (image + 128))               # learner-side copy of one rollout
    fixed = 1.5 * 2 ** 30                                  # learner process: torch, MPS context, optimiser
    fit = max(1, int((budget - fixed) // per_env))
    if fit < args.envs:
        print(f'Memory budget {budget / 2 ** 30:.1f} GB fits {fit} workers; reducing --envs '
              f'{args.envs} -> {fit} to avoid swapping (override with --memory-budget-gb).', flush=True)
    return min(args.envs, fit)


# ----------------------------------------------------------------------------------------------
# Train / evaluate
# ----------------------------------------------------------------------------------------------
def save_checkpoint(args, net, optimizer, update, settings):
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.checkpoint.with_suffix('.tmp')
    torch.save(dict(policy={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    optimizer=optimizer.state_dict(), update=update, seed=args.seed, horizon=args.horizon,
                    render_quality=settings['quality'], image_size=settings['size'],
                    timestep=settings['physics']['timestep'], fast_physics=settings['physics']['fast'],
                    rollout_steps=args.steps, envs=args.envs, batch_size=args.batch_size,
                    epochs=args.epochs), temporary)
    temporary.replace(args.checkpoint)


def evaluate(args, net, settings):
    env = Environment(args.seed, args.horizon, settings['quality'], settings['size'], settings['physics'])
    try:
        frame, proprio = env.reset()
        wins = 0
        for episode in range(args.episodes):
            done = False
            while not done:
                with torch.inference_mode():
                    dist, _ = net(torch.from_numpy(frame)[None], torch.from_numpy(proprio)[None])
                    action = dist.mean[0].numpy()
                _, done, success = env.step(action)
                frame, proprio = env.reset() if done else env.observe()
            wins += int(success)
            print(f'Episode {episode + 1}: success={success}', flush=True)
        print(f'Success: {wins}/{args.episodes}')
    finally:
        env.close()


def train(args, net, optimizer, device, first, settings, overlap):
    envs, steps, size = args.envs, args.steps, settings['size']
    total = envs * steps
    batch_size = min(args.batch_size, total)
    parameter_count = sum(p.numel() for p in net.parameters())
    viewer = TrainingViewer() if args.viewer else None
    config = dict(seed=args.seed, horizon=args.horizon, quality=settings['quality'], size=size,
                  physics=settings['physics'], steps=steps, watch=viewer is not None)
    slots = 2 if overlap else 1
    spec = rollout_spec(slots, envs, steps, size, parameter_count, viewer.snapshot_size if viewer else 0)
    workers = RolloutWorkers(envs, spec, config)
    data = workers.shared
    pump = (lambda: viewer.update(data['snapshot'])) if viewer else None

    def publish():
        flat = torch.cat([p.detach().reshape(-1) for p in net.parameters()]).float().cpu().numpy()
        data['weights'][:] = flat

    def learn(slot):
        rewards, dones = data['rewards'][slot], data['dones'][slot]
        values, bootstrap = data['values'][slot], data['bootstrap'][slot]
        advantages = generalized_advantages(rewards, dones, values, bootstrap)
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
        x = torch.from_numpy(data['images'][slot].reshape(total, size, size, 3)).to(device)
        q = torch.from_numpy(data['proprio'][slot].reshape(total, PROPRIO)).to(device)
        a = torch.from_numpy(data['actions'][slot].reshape(total, ACTIONS)).to(device)
        old_log = torch.from_numpy(data['logp'][slot].reshape(total)).to(device)
        adv = torch.from_numpy(np.ascontiguousarray(advantages.reshape(total))).to(device)
        ret = torch.from_numpy(np.ascontiguousarray(returns.reshape(total))).to(device)
        loss = None
        for _ in range(args.epochs):
            for ids in torch.randperm(total, device=device).split(batch_size):
                dist, value = net(x[ids], q[ids])
                ratio = (dist.log_prob(a[ids]).sum(-1) - old_log[ids]).exp()
                policy_loss = -torch.minimum(ratio * adv[ids], ratio.clamp(.8, 1.2) * adv[ids]).mean()
                loss = policy_loss + .5 * (value - ret[ids]).square().mean() - .001 * dist.entropy().sum(-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), .5)
                optimizer.step()
                if pump:
                    pump()
        # One host sync per update instead of one per minibatch.
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        result = loss.item()
        del x, q, a, old_log, adv, ret, loss
        if device == 'mps':
            torch.mps.empty_cache()  # hand cached GPU buffers back (unified memory = RAM)
        return result

    swap_baseline, swap_warned = swap_used_mb() or 0., False
    rates = []
    try:
        publish()
        workers.start(0)
        workers.wait(pump)
        rss = [process_rss_mb(process.pid) for process in workers.processes]
        if all(r is not None for r in rss):
            print(f'Workers use {sum(rss) / len(rss):.0f} MB each ({sum(rss) / 1024:.1f} GB total); '
                  f'--worker-memory-mb is {args.worker_memory_mb}.', flush=True)
        previous = time.perf_counter()
        for k in range(args.updates):
            slot = k % slots
            nxt = (k + 1) % slots
            more = k + 1 < args.updates
            if overlap and more:
                workers.start(nxt)  # collect the next rollout while we train on this one
            learn_started = time.perf_counter()
            loss = learn(slot)
            learn_seconds = time.perf_counter() - learn_started
            wait_started = time.perf_counter()
            if more:
                if overlap:
                    workers.wait(pump)
                publish()
                if not overlap:
                    workers.start(nxt)
                    workers.wait(pump)
            wait_seconds = time.perf_counter() - wait_started
            update = first + k + 1
            if update % args.save_every == 0 or not more:
                save_checkpoint(args, net, optimizer, update, settings)
            now = time.perf_counter()
            episodes, wins = data['stats'][slot].sum(0)
            swap = swap_used_mb()
            if swap is not None and swap > swap_baseline + 256 and not swap_warned:
                print(f'WARNING: swap use grew by {swap - swap_baseline:.0f} MB; lower --envs, '
                      f'--image-size or --steps.', flush=True)
                swap_warned = True
            print(f'Update {update}: reward={data["rewards"][slot].mean():.4f} '
                  f'successes={int(wins)}/{int(episodes)} loss={loss:.4f} seconds={now - previous:.2f} '
                  f'learn_seconds={learn_seconds:.2f} wait_seconds={wait_seconds:.2f} '
                  f'steps_per_second={total / (now - previous):.1f}'
                  + (f' swap_mb={swap:.0f}' if swap is not None else ''), flush=True)
            rates.append(total / (now - previous))
            previous = now
        return rates
    finally:
        workers.close()
        if viewer is not None:
            viewer.close()


def benchmark(args, device, settings, overlap):
    """Short timed runs to find the fastest worker count (and overlap setting) on this machine."""
    import copy
    import statistics
    import tempfile
    size = settings['size']
    probe = copy.copy(args)
    probe.envs = 64
    cap = fit_envs(probe, size, 2 if overlap else 1)
    candidates = [n for n in (2, 4, 6, 8, 10, 12, 14, 16) if n <= min(cap, os.cpu_count() or 1)] or [1]
    scratch = Path(tempfile.mkdtemp()) / 'benchmark.pt'

    def trial(envs, mode):
        run = copy.copy(args)
        run.envs, run.updates, run.viewer, run.checkpoint = envs, 4, False, scratch
        net = Policy(size).to(device)
        rates = train(run, net, torch.optim.Adam(net.parameters(), lr=args.lr), device, 0, settings, mode)
        rate = statistics.median(rates[1:] or rates)  # first update still warms up
        print(f'>>> envs={envs} overlap={mode}: {rate:.0f} steps/s', flush=True)
        return rate

    results = {(n, overlap): trial(n, overlap) for n in candidates}
    best = max(results, key=results.get)
    other = (best[0], not overlap)
    results[other] = trial(*other)
    best = max(results, key=results.get)
    print(f'\nFastest: --envs {best[0]} --overlap {"on" if best[1] else "off"} '
          f'({results[best]:.0f} steps/s)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['train', 'evaluate', 'benchmark'],
                   help='benchmark = timed trial runs that report the fastest --envs/--overlap for this machine')
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--steps', type=int, default=256,
                   help='Control steps per environment before each PPO update')
    p.add_argument('--envs', type=int, default=min(8, os.cpu_count() or 1),
                   help='Parallel MuJoCo processes for training (sweep this; ~performance cores is best)')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--horizon', type=int, default=400)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--viewer', action='store_true',
                   help='Watch actual training worker 0 (on macOS run with mjpython)')
    p.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    p.add_argument('--threads', type=int, default=None,
                   help='Learner CPU threads (default: 2 with MPS, all logical cores on CPU). '
                        'Workers always use 1 thread each.')
    p.add_argument('--gpu-memory-fraction', type=float, default=.25,
                   help='MPS allocator limit relative to recommended working set (~2.7 GB on a 16 GB Mac); '
                        '0 = uncapped')
    p.add_argument('--batch-size', type=int, default=256,
                   help='PPO minibatch size (effective size is capped by --steps times --envs)')
    p.add_argument('--overlap', choices=['auto', 'on', 'off'], default='auto',
                   help='Collect rollout k+1 while training on rollout k (one update stale). auto = on with MPS')
    p.add_argument('--save-every', type=int, default=1, help='Checkpoint every N updates (always at the end)')
    p.add_argument('--memory-budget-gb', type=float, default=None,
                   help='RAM the run may use; --envs is reduced to fit (default: min(60%% of total RAM, 70%% of free RAM))')
    p.add_argument('--worker-memory-mb', type=int, default=700,
                   help='Estimated RAM per worker process, used for the budget (check Activity Monitor)')
    p.add_argument('--render-quality', choices=['auto', 'fast', 'full'], default='auto')
    p.add_argument('--image-size', type=int, default=None,
                   help='Square camera resolution (default 64, or the checkpoint value). Try 48 or 32 for speed.')
    p.add_argument('--timestep', type=float, default=None,
                   help='Override the MuJoCo timestep (changes dynamics; default: from the XML)')
    p.add_argument('--fast-physics', action=argparse.BooleanOptionalAction, default=None,
                   help='Cap solver iterations at 20 and disable noslip. Default: on for new runs, '
                        'off when resuming a checkpoint that did not use it')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'models/closed_loop_policy.pt')
    args = p.parse_args()
    counts = [args.updates, args.steps, args.epochs, args.episodes, args.horizon, args.batch_size,
              args.envs, args.save_every]
    if args.threads is not None:
        counts.append(args.threads)
    if min(counts) < 1 or args.steps < 2:
        p.error('counts must be positive and --steps must be at least 2')
    if not 0 <= args.gpu_memory_fraction <= 2:
        p.error('--gpu-memory-fraction must be between 0 and 2')
    if args.viewer and args.mode != 'train':
        p.error('--viewer currently supports train mode')
    torch.manual_seed(args.seed)

    available = torch.backends.mps.is_available()
    if args.device == 'mps' and not available:
        p.error('MPS unavailable in this process. Run with access to the macOS graphics session.')
    device = 'mps' if available and args.device != 'cpu' and args.mode != 'evaluate' else 'cpu'
    overlap = args.mode != 'evaluate' and (args.overlap == 'on' or (args.overlap == 'auto' and device == 'mps'))
    threads = args.threads or (2 if device == 'mps' else (os.cpu_count() or 1))
    torch.set_num_threads(threads)
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(args.gpu_memory_fraction)

    state = None
    if args.resume or args.mode == 'evaluate':
        state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    saved = state or {}
    quality = args.render_quality
    if quality == 'auto':
        quality = saved.get('render_quality', 'full') if state else 'fast'
    size = args.image_size or saved.get('image_size', 64)
    if state and size != saved.get('image_size', 64):
        p.error(f'checkpoint was trained at --image-size {saved.get("image_size", 64)}')
    settings = dict(quality=quality, size=size, physics=dict(
        timestep=args.timestep if args.timestep is not None else saved.get('timestep'),
        fast=bool(args.fast_physics if args.fast_physics is not None
                  else (saved.get('fast_physics', False) if state else True))))

    if args.mode == 'benchmark':
        benchmark(args, device, settings, overlap)
        return

    if args.mode == 'train':
        args.envs = fit_envs(args, size, 2 if overlap else 1)
    net = Policy(size).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    first = 0
    if state:
        net.load_state_dict(state['policy'])
        if args.resume:
            optimizer.load_state_dict(state['optimizer'])
            first = state['update']
    print(f'Learner={device}; actors=cpu (in-worker); learner_threads={threads}; rendering={quality}; '
          f'image={size}x{size}; overlap={overlap}; physics={settings["physics"]}; '
          f'GPU memory fraction={args.gpu_memory_fraction} (0=uncapped); '
          f'envs={args.envs if args.mode == "train" else 1}; rollout_per_env={args.steps}; '
          f'minibatch={min(args.batch_size, args.steps * args.envs)}; epochs={args.epochs}', flush=True)

    if args.mode == 'evaluate':
        evaluate(args, net, settings)
    else:
        train(args, net, optimizer, device, first, settings, overlap)


if __name__ == '__main__':
    main()
