"""RTX PRO 6000 CUDA variant; see ../RTX_PRO_6000.md.

Closed-loop RGB + proprioception PPO. No demonstrations, IK or motion phases.

Reward policy
  Potential-based shaping, r = 0.99 * phi(s') - phi(s) - 0.001 + 20 * success, so shaping can't change
  which policy is optimal. Three reward modes:

  --reward original: phi = reach + lift + 2 * near
      reach = exp(-20 * |jaw midpoint - (object + 1.6 cm)|)      pull the gripper to the object
      lift  = clip(object height / 6 cm, 0, 1)                    raise the object
      near  = exp(-15 * |object xy - target xy|)                  carry it to the target
  --reward staged  : phi = reach + 2 * lift + (3 if lifted before else 0.5) * near
                     (stops "push the object to the target without ever lifting it" being the best plan)
  --reward grasp   : (default for new runs) wide + narrow kernels so there is gradient from anywhere in the
                     workspace, a contact-based grasp term (jaws touching the object, gated by reach), and
                     after the first lift a place term that pays for carrying AND lowering at the target:
        before first lift: phi = reach + 1.5 * grasp + 3 * lift + 0.2 * near
        after first lift : phi = reach + 1.5 * grasp + 3 + 4 * near + 4 * near * (1 - lift)
        reach = 0.5 exp(-4 d) + 0.5 exp(-30 d)   near = 0.5 exp(-4 d) + 0.5 exp(-25 d)

  Success (+20, episode ends) = lifted at some point, every object vertex inside +-tolerance of the
  target in xy, upright, resting on the table, touching no robot part, and still, for 10 steps in a row.
  --tol-start > 0.04 starts with a looser tolerance and tightens it (x0.85) whenever the recent
  success rate passes 30%, down to the real 0.04.

Architecture
  * Workers are torch-free: each owns one MuJoCo environment and a numpy copy of the policy, runs a full
    rollout locally and writes samples into shared memory. That removes per-step IPC and the ~hundreds
    of MB torch costs per process.
  * The learner publishes weights into shared memory; workers copy them at the start of a rollout.
  * --overlap collects rollout k+1 while the learner trains on rollout k (one update of staleness; PPO's
    stored behaviour log-probs keep the ratio correct).
  * The critic can see privileged state (object pose, target, jaw position); the actor only sees RGB
    and joint state.
  * The log reports lifted=<episodes that were ever lifted>/<episodes>, grasp=<mean jaw-contact score>
    and unstable=<physics blow-ups MuJoCo auto-reset; those episodes are ended with reward -1>.
    It should stay at 0; if not, see --fast-physics.
"""
import argparse
import inspect
import math
import multiprocessing as mp
import os
import sys
import shutil
import time
from multiprocessing import shared_memory
from multiprocessing.connection import wait as wait_connections
from pathlib import Path

# Workers must be strictly single-threaded: BLAS/Accelerate threads inside many workers oversubscribe the
# CPU. Must be set before numpy is imported.
if mp.current_process().name.startswith('ppo-worker'):
    for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUMTHREADS',
                 'NUMEXPR_NUM_THREADS'):
        os.environ[_var] = '1'

# Headless NVIDIA rendering on the remote Linux machine. Override for desktop use.
if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import mujoco
from numpy.lib.stride_tricks import sliding_window_view

# Workers are spawned and re-import this file. They never need torch, so skip it there.
IS_WORKER = mp.current_process().name.startswith('ppo-worker')
if not IS_WORKER:
    import torch
    from torch import nn
    from torch.distributions import Distribution, Normal
    Distribution.set_default_validate_args(False)  # argument validation costs time on every call

ROOT = Path(__file__).resolve().parent.parent
ACTIONS = 6
PROPRIO = 3 * ACTIONS
PRIV = 22
TOLERANCE = .04
HALF_LOG_2PI = .5 * math.log(2 * math.pi)
STATS = 5  # episodes, successes, ever-lifted episodes, summed grasp score, unstable physics resets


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


def check_task():
    """Print the object's footprint and resting height: success is impossible if either is off."""
    model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    vertices = hull_vertices(model, int(model.geom('table').dataid[0]))
    world = vertices @ data.geom('table').xmat.reshape(3, 3).T
    best = math.inf
    for angle in np.linspace(0, math.pi, 91):
        c, s = math.cos(angle), math.sin(angle)
        xy = world[:, :2] @ np.array([[c, -s], [s, c]]).T
        best = min(best, float(np.ptp(xy, axis=0).max()))
    print(f'Object: {np.ptp(world[:, 0]) * 100:.1f} x {np.ptp(world[:, 1]) * 100:.1f} cm footprint, '
          f'{np.ptp(world[:, 2]) * 100:.1f} cm tall; fits a {best * 100:.1f} cm square at best '
          f'(success needs {2 * TOLERANCE * 100:.0f} cm).', flush=True)
    if best > 2 * TOLERANCE:
        print('WARNING: the object is larger than the success square, so placement can never succeed at the '
              'final tolerance. Increase the 0.04 tolerance or use a smaller object.', flush=True)
    # Resting height: the success test requires abs(body z) < 3 mm, which only works if the body origin
    # sits at table height when the object rests on the table.
    object_q = int(model.joint('table_free').qposadr[0])
    data.qpos[object_q:object_q + 2] = (.23, 0.)
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)
    rest = float(data.body('table_object').xpos[2])
    print(f'Object resting z after settling: {rest * 1000:.1f} mm '
          f'(success needs |z| < 3 mm).', flush=True)
    if abs(rest) >= .003:
        print('WARNING: the resting z is outside the success window, so success can never trigger. '
              'Change the z test in Environment.step to compare against this resting height.', flush=True)


class Environment:
    """Observations are (HWC uint8 frame, float32 proprio). Both arrays are reused between calls."""

    def __init__(self, seed=0, horizon=400, render_quality="fast", size=64, physics=None,
                 reward='grasp', tolerance=TOLERANCE):
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
        physics = physics or {}
        apply_physics(self.model, physics.get('timestep'), physics.get('fast', False))
        self.data = mujoco.MjData(self.model)
        self.size = size
        self.reward_mode = reward
        self.tolerance = tolerance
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
        self.priv = np.zeros(PRIV, np.float32)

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
        self.table_geom = self.model.geom('table').id  # NB: the geom called 'table' is the manipulated object
        self.non_world_geom = self.model.geom_bodyid != 0
        # Bodies of the two jaws, used by the grasp-contact reward term.
        self.jaw_bodies = (int(self.model.geom_bodyid[self.model.geom('fixed_jaw_sph_tip1').id]),
                           int(self.model.geom_bodyid[self.model.geom('moving_jaw_sph_tip1').id]))
        self.lift_offset = np.array([0., 0., .016])
        self.target = np.zeros(2)
        self.steps = self.stable = 0
        self.lifted = False
        self.last_grasp = 0.
        self.unstable_resets = 0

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

    def privileged(self):
        """Critic-only state: object pose/velocity, target, jaw position, lifted flag, time fraction."""
        p = self.priv
        hand = (self.jaw1.xpos + self.jaw2.xpos) / 2
        p[0:3] = self.obj.xpos * 5
        p[3:12] = self.obj.xmat
        p[12:15] = self.data.qvel[self.object_v:self.object_v + 3]
        p[15:17] = self.target * 5
        p[17:20] = hand * 5
        p[20] = self.lifted
        p[21] = self.steps / self.horizon
        return p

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
        self.last_grasp = 0.
        self.previous_potential = self.potential()
        return self.observe()

    def grasp(self):
        """0, 0.5 or 1: how many of the two jaw bodies are touching the object right now."""
        c = self.data.contact
        g1, g2 = c.geom1, c.geom2
        mask = (g1 == self.table_geom) | (g2 == self.table_geom)
        if not mask.any():
            return 0.
        other = np.where(g1[mask] == self.table_geom, g2[mask], g1[mask])
        bodies = self.model.geom_bodyid[other]
        return .5 * bool((bodies == self.jaw_bodies[0]).any()) + .5 * bool((bodies == self.jaw_bodies[1]).any())

    def potential(self):
        hand = (self.jaw1.xpos + self.jaw2.xpos) / 2
        obj = self.obj.xpos
        to_object = hand - (obj + self.lift_offset)
        to_target = obj[:2] - self.target
        d_obj = math.sqrt(to_object @ to_object)
        d_tgt = math.sqrt(to_target @ to_target)
        lift = min(max(obj[2] / .06, 0.), 1.)

        if self.reward_mode == 'original':
            return math.exp(-20 * d_obj) + lift + 2 * math.exp(-15 * d_tgt)
        if self.reward_mode == 'staged':
            # carrying toward the target is only worth a lot after the object has been lifted once
            return (math.exp(-20 * d_obj) + 2 * lift
                    + (3. if self.lifted else .5) * math.exp(-15 * d_tgt))

        # 'grasp': wide kernel = gradient from anywhere in the workspace, narrow kernel = precision.
        reach = .5 * math.exp(-4 * d_obj) + .5 * math.exp(-30 * d_obj)
        near = .5 * math.exp(-4 * d_tgt) + .5 * math.exp(-25 * d_tgt)
        self.last_grasp = self.grasp()
        grasp = self.last_grasp * reach  # only counts when the hand is actually at the object
        if not self.lifted:
            return reach + 1.5 * grasp + 3 * lift + .2 * near
        # After the first lift, height no longer pays; carrying, then lowering over the target, does.
        return reach + 1.5 * grasp + 3. + 4 * near + 4 * near * (1 - lift)

    def step(self, raw_action):
        """Advance physics only. Returns (reward, done, success); call observe() or reset() after."""
        d = self.data
        # Bounded target increments, identical semantics for arm and gripper.
        np.clip(d.ctrl + .10 * np.tanh(raw_action), self.low, self.high, out=d.ctrl)
        t0 = d.time
        mujoco.mj_step(self.model, d, nstep=self.frame_skip)
        self.steps += 1
        if d.time < t0 + self.frame_skip * self.model.opt.timestep - 1e-9:
            # MuJoCo hit a bad QACC and silently reset the state mid-step. Discard the transition so a
            # glitched object (flung, teleported) can never count as a lift or a success.
            self.unstable_resets += 1
            return -1., True, False
        obj = self.obj
        if obj.xpos[2] > .05:
            self.lifted = True
        placed = False
        # Cheapest tests first; the expensive ones only run when everything before them passed.
        if (self.lifted and obj.xmat[8] > .98 and abs(obj.xpos[2]) < .003
                and np.linalg.norm(d.qvel[self.object_v:self.object_v + 6]) < .01):
            R = self.table.xmat.reshape(3, 3)
            xy = self.vertices @ R[:2].T + self.table.xpos[:2]
            if np.abs(xy - self.target).max() <= self.tolerance:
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
# Torch-free policy for the workers (mirrors Policy.forward exactly; verified at startup)
# ----------------------------------------------------------------------------------------------
class NumpyPolicy:
    def __init__(self, layout, size, privileged, seed):
        self.layout, self.privileged = layout, privileged
        self.rng = np.random.default_rng(seed)
        side = size
        for kernel in (5, 3, 3):
            side = (side - kernel) // 2 + 1
        self.side = side
        self.flat = np.empty(32 * side * side + PROPRIO, dtype=np.float32)

    def load(self, flat):
        """Copy a flat float32 weight vector (named_parameters order) into private arrays."""
        p, offset = {}, 0
        for name, shape in self.layout:
            n = int(np.prod(shape))
            p[name] = np.array(flat[offset:offset + n], dtype=np.float32).reshape(shape)
            offset += n
        self.convs = []
        for i in (0, 2, 4):
            w = p[f'vision.{i}.weight']
            mat = np.ascontiguousarray(w.reshape(w.shape[0], -1).T)
            if i == 0:
                mat = mat * np.float32(1 / 255)  # fold the uint8 -> [0, 1] scaling into the first conv
            self.convs.append((mat, p[f'vision.{i}.bias'], w.shape[2:]))
        # Fold CHW -> HWC feature ordering into the weights once per rollout.
        # This avoids transposing and concatenating activations at every control step.
        trunk = p['trunk.0.weight']
        vision = trunk[:, :-PROPRIO].reshape(128, 32, self.side, self.side)
        weights = np.empty_like(trunk)
        weights[:, :-PROPRIO] = vision.transpose(0, 2, 3, 1).reshape(128, -1)
        weights[:, -PROPRIO:] = trunk[:, -PROPRIO:]
        self.trunk = (weights, p['trunk.0.bias'])
        self.actor = (p['actor.weight'], p['actor.bias'])
        self.std = np.exp(np.clip(p['log_std'], -5, 1)).astype(np.float32)
        if self.privileged:
            self.critic = [(p['critic.0.weight'], p['critic.0.bias']), (p['critic.2.weight'], p['critic.2.bias'])]
        else:
            self.critic = [(p['critic.weight'], p['critic.bias'])]

    def features(self, frame, proprio):
        x = frame.astype(np.float32)  # HWC, 0..255 (scaling is folded into conv 0)
        for weights, bias, (kh, kw) in self.convs:
            windows = sliding_window_view(x, (kh, kw), axis=(0, 1))[::2, ::2]  # (oh, ow, C, kh, kw)
            oh, ow = windows.shape[:2]
            x = windows.reshape(oh * ow, -1) @ weights
            x += bias
            np.maximum(x, 0, out=x)
            x = x.reshape(oh, ow, -1)
        flat = self.flat
        flat[:-PROPRIO] = x.reshape(-1)
        flat[-PROPRIO:] = proprio
        w, b = self.trunk
        return np.tanh(w @ flat + b)

    def value(self, features, priv):
        if self.privileged:
            (w0, b0), (w1, b1) = self.critic
            hidden = np.tanh(w0 @ np.concatenate([features, priv]) + b0)
            return (w1 @ hidden + b1).item()
        w, b = self.critic[0]
        return (w @ features + b).item()

    def distribution(self, frame, proprio, priv):
        features = self.features(frame, proprio)
        return self.actor[0] @ features + self.actor[1], self.std, self.value(features, priv)

    def act(self, frame, proprio, priv):
        features = self.features(frame, proprio)
        mean = self.actor[0] @ features + self.actor[1]
        action = mean + self.std * self.rng.standard_normal(ACTIONS).astype(np.float32)
        z = (action - mean) / self.std
        logp = float(np.sum(-.5 * z * z - np.log(self.std)) - ACTIONS * HALF_LOG_2PI)
        return action, logp, self.value(features, priv)

    def bootstrap(self, frame, proprio, priv):
        return self.value(self.features(frame, proprio), priv)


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
        'live_images': (np.uint8, (envs, size, size, 3)),
        'live_proprio': (np.float32, (envs, PROPRIO)),
        'live_priv': (np.float32, (envs, PRIV)),
        'live_result': (np.float32, (envs, ACTIONS + 2)),
        'images': (np.uint8, (slots, envs, steps, size, size, 3)),
        'proprio': (np.float32, (slots, envs, steps, PROPRIO)),
        'priv': (np.float32, (slots, envs, steps, PRIV)),
        'actions': (np.float32, (slots, envs, steps, ACTIONS)),
        'logp': (np.float32, (slots, envs, steps)),
        'values': (np.float32, (slots, envs, steps)),
        'rewards': (np.float32, (slots, envs, steps)),
        'dones': (np.bool_, (slots, envs, steps)),
        'bootstrap': (np.float32, (slots, envs)),
        'stats': (np.float64, (slots, envs, STATS)),  # episodes, wins, lifted episodes, grasp sum, unstable
        'weights': (np.float32, (parameter_count,)),
        'curriculum': (np.float64, (2,)),  # [success tolerance, unused]
        'snapshot': (np.float64, (max(snapshot_size, 1),)),
    }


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
# Torch policy (learner only)
# ----------------------------------------------------------------------------------------------
if not IS_WORKER:
    class Policy(nn.Module):
        def __init__(self, size=64, privileged=False):
            super().__init__()
            self.privileged = privileged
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
            if privileged:  # asymmetric critic: image features + privileged simulator state
                self.critic = nn.Sequential(nn.Linear(128 + PRIV, 128), nn.Tanh(), nn.Linear(128, 1))
            else:
                self.critic = nn.Linear(128, 1)
            self.log_std = nn.Parameter(torch.full((ACTIONS,), -.5))
            nn.init.orthogonal_(self.actor.weight, .01)
            nn.init.zeros_(self.actor.bias)

        def forward(self, rgb, proprio, priv=None):
            """rgb: uint8 [N, H, W, 3]; proprio: float32 [N, PROPRIO]; priv: float32 [N, PRIV] or None."""
            image = rgb.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last) / 255
            features = self.trunk(torch.cat([self.vision(image), proprio], dim=-1))
            dist = Normal(self.actor(features), self.log_std.clamp(-5, 1).exp())
            if not self.privileged:
                return dist, self.critic(features).squeeze(-1)
            value = None if priv is None else self.critic(torch.cat([features, priv], dim=-1)).squeeze(-1)
            return dist, value


    def verify_numpy_policy(net, size, privileged):
        """The workers' numpy forward pass must match torch; refuse to train if it doesn't."""
        import copy
        check = copy.deepcopy(net).cpu()
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in check.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * .1)
        layout = [(name, tuple(p.shape)) for name, p in check.named_parameters()]
        flat = torch.cat([p.detach().reshape(-1) for p in check.parameters()]).float().numpy()
        policy = NumpyPolicy(layout, size, privileged, 0)
        policy.load(flat)
        rng = np.random.default_rng(1)
        frame = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        proprio = rng.normal(size=PROPRIO).astype(np.float32)
        priv = rng.normal(size=PRIV).astype(np.float32)
        with torch.no_grad():
            dist, value = check(torch.from_numpy(frame)[None], torch.from_numpy(proprio)[None],
                                torch.from_numpy(priv)[None])
        mean, std, value_np = policy.distribution(frame, proprio, priv)
        for name, a, b in (('mean', dist.mean[0].numpy(), mean), ('std', dist.stddev[0].numpy(), std),
                           ('value', value.numpy(), np.array([value_np]))):
            if not np.allclose(a, b, rtol=1e-3, atol=1e-4):
                raise RuntimeError(f'numpy policy mismatch on {name}: max error {np.abs(a - b).max():.2e}')


# ----------------------------------------------------------------------------------------------
# Rollout workers
# ----------------------------------------------------------------------------------------------
def rollout_worker(connection, index, shm_name, spec, config):
    """Owns MuJoCo, graphics state and a numpy policy copy inside a spawned process."""
    env = shared = None
    try:
        shared = SharedArrays(spec, shm_name)
        env = Environment(config['seed'] + index, config['horizon'], config['quality'], config['size'],
                          config['physics'], config['reward'])
        policy = NumpyPolicy(config['layout'], config['size'], config['privileged'], config['seed'] + 1000 + index)
        weights, curriculum = shared['weights'], shared['curriculum']
        steps = config['steps']
        nq, nv, nu = env.model.nq, env.model.nv, env.model.nu
        snapshot = shared['snapshot'] if (config['watch'] and index == 0) else None

        def reset():
            env.tolerance = float(curriculum[0])  # curriculum: tightened by the learner as success improves
            return env.reset()

        def gpu_infer(frame, proprio, priv):
            shared['live_images'][index] = frame
            shared['live_proprio'][index] = proprio
            shared['live_priv'][index] = priv
            connection.send(('infer', None))
            command, _ = connection.recv()
            if command != 'inferred':
                raise EOFError()
            return shared['live_result'][index].copy()

        frame, proprio = reset()
        priv = env.privileged()
        while True:
            command, slot = connection.recv()
            if command == 'close':
                break
            if command != 'collect':
                raise ValueError(f'Unknown worker command: {command}')
            if not config['gpu_actors']:
                policy.load(weights)
            images, props, privs = (shared[k][slot, index] for k in ('images', 'proprio', 'priv'))
            actions, logp = shared['actions'][slot, index], shared['logp'][slot, index]
            values, rewards = shared['values'][slot, index], shared['rewards'][slot, index]
            dones = shared['dones'][slot, index]
            episodes = wins = lifted_episodes = 0
            unstable_before = env.unstable_resets
            grasp_sum = 0.
            for t in range(steps):
                images[t] = frame
                props[t] = proprio
                privs[t] = priv
                if config['gpu_actors']:
                    result = gpu_infer(frame, proprio, priv)
                    action, logp[t], values[t] = result[:ACTIONS], result[ACTIONS], result[ACTIONS + 1]
                else:
                    action, logp[t], values[t] = policy.act(frame, proprio, priv)
                actions[t] = action
                reward, done, success = env.step(action)
                rewards[t] = reward
                dones[t] = done
                grasp_sum += env.last_grasp
                if done:
                    episodes += 1
                    wins += success
                    lifted_episodes += env.lifted
                    frame, proprio = reset()  # renders once; no wasted terminal render
                else:
                    frame, proprio = env.observe()
                priv = env.privileged()
                if snapshot is not None:
                    d = env.data
                    snapshot[:nq] = d.qpos
                    snapshot[nq:nq + nv] = d.qvel
                    snapshot[nq + nv:nq + nv + nu] = d.ctrl
                    snapshot[nq + nv + nu] = d.time
                    snapshot[nq + nv + nu + 1:nq + nv + nu + 3] = env.target
                    snapshot[nq + nv + nu + 3] = 1.
            shared['bootstrap'][slot, index] = (gpu_infer(frame, proprio, priv)[-1]
                if config['gpu_actors'] else policy.bootstrap(frame, proprio, priv))
            shared['stats'][slot, index] = (episodes, wins, lifted_episodes, grasp_sum,
                                            env.unstable_resets - unstable_before)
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
            weights = curriculum = None
            shared.close()
        connection.close()


class RolloutWorkers:
    def __init__(self, count, spec, config):
        self.shared = SharedArrays(spec)
        self.connections, self.processes, self.pending = [], [], set()
        context = mp.get_context('spawn')  # Never fork an initialized Metal/OpenGL runtime.
        try:
            for index in range(count):
                parent, child = context.Pipe()
                process = context.Process(target=rollout_worker, daemon=True, name=f'ppo-worker-{index}',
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


class GPUActorWorkers(RolloutWorkers):
    """One batched policy call per control step; workers only simulate and render."""
    def __init__(self, count, spec, config, net, device):
        self.net, self.device = net, device
        self.privileged = config['privileged']
        super().__init__(count, spec, config)

    def wait(self, pump=None, timeout=600):
        while self.pending:
            statuses = []
            deadline = time.monotonic() + timeout
            for index in sorted(self.pending):
                connection = self.connections[index]
                while not connection.poll(.05):
                    if pump:
                        pump()
                    if not self.processes[index].is_alive():
                        raise RuntimeError(f'Worker {index} exited unexpectedly')
                    if time.monotonic() > deadline:
                        raise RuntimeError('GPU rollout workers timed out')
                try:
                    status, result = connection.recv()
                except EOFError as error:
                    raise RuntimeError('GPU rollout worker disconnected') from error
                if status == 'error':
                    raise RuntimeError(result)
                statuses.append(status)
            if all(status == 'ok' for status in statuses):
                self.pending.clear()
                return
            if not all(status == 'infer' for status in statuses):
                raise RuntimeError(f'Inconsistent GPU rollout requests: {statuses}')
            data = self.shared
            with torch.no_grad():
                x = torch.from_numpy(data['live_images']).to(self.device)
                q = torch.from_numpy(data['live_proprio']).to(self.device)
                u = torch.from_numpy(data['live_priv']).to(self.device) if self.privileged else None
                dist, value = self.net(x, q, u)
                # Generate noise on CPU to avoid backend-specific random operator gaps.
                noise = torch.randn_like(dist.mean)
                action = dist.mean + dist.stddev * noise
                logp = dist.log_prob(action).sum(-1)
                result = torch.cat((action, logp[:, None], value[:, None]), dim=1)
                data['live_result'][:] = result.cpu().numpy()
            for connection in self.connections:
                connection.send(('inferred', None))
            if pump:
                pump()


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
# Train / evaluate
# ----------------------------------------------------------------------------------------------
def save_checkpoint(args, net, optimizer, update, settings, tolerance):
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.checkpoint.with_suffix('.tmp')
    torch.save(dict(policy={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    optimizer=optimizer.state_dict(), update=update, seed=args.seed, horizon=args.horizon,
                    render_quality=settings['quality'], image_size=settings['size'],
                    timestep=settings['physics']['timestep'], fast_physics=settings['physics']['fast'],
                    reward=settings['reward'], privileged=settings['privileged'], tolerance=tolerance,
                    rollout_steps=args.steps, envs=args.envs, batch_size=args.batch_size,
                    epochs=args.epochs), temporary)
    temporary.replace(args.checkpoint)


def evaluate(args, net, settings):
    env = Environment(args.seed, args.horizon, settings['quality'], settings['size'], settings['physics'],
                      settings['reward'])  # always judged at the real tolerance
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
    if args.actors == 'gpu':
        overlap = False
    envs, steps, size = args.envs, args.steps, settings['size']
    privileged = settings['privileged']
    total = envs * steps
    batch_size = min(args.batch_size, total)
    parameter_count = sum(p.numel() for p in net.parameters())
    verify_numpy_policy(net, size, privileged)
    viewer = TrainingViewer() if args.viewer else None
    config = dict(gpu_actors=args.actors == 'gpu', seed=args.seed, horizon=args.horizon, quality=settings['quality'], size=size,
                  physics=settings['physics'], steps=steps, watch=viewer is not None,
                  reward=settings['reward'], privileged=privileged,
                  layout=[(name, tuple(p.shape)) for name, p in net.named_parameters()])
    slots = 2 if overlap else 1
    spec = rollout_spec(slots, envs, steps, size, parameter_count, viewer.snapshot_size if viewer else 0)
    # Reserve RAM for the OS, learner and per-worker MuJoCo model/renderer.
    # This is a conservative estimate, not a guarantee of peak RSS.
    shared_bytes = sum(((int(np.prod(shape)) * np.dtype(dtype).itemsize + 63) // 64) * 64
                       for dtype, shape in spec.values())
    estimated = shared_bytes + envs * 512 * 1024**2 + 4 * 1024**3
    if estimated > 24 * 1024**3:
        raise ValueError('Estimated host memory exceeds the 24 GiB budget for a 32 GB machine; '
                         'reduce --envs, --steps or --image-size.')
    if sys.platform.startswith('linux') and Path('/dev/shm').exists():
        if shared_bytes > shutil.disk_usage('/dev/shm').free * .9:
            raise ValueError('Insufficient /dev/shm space; increase container --shm-size '
                             'or reduce --envs/--steps.')
    print(f'Shared rollouts: {shared_bytes / 1024**2:.0f} MiB; '
          f'estimated host budget: {estimated / 1024**3:.1f} GiB', flush=True)
    workers = (GPUActorWorkers(envs, spec, config, net, device) if args.actors == 'gpu'
               else RolloutWorkers(envs, spec, config))
    data = workers.shared
    pump = (lambda: viewer.update(data['snapshot'])) if viewer else None
    tolerance = settings['tolerance']
    data['curriculum'][0] = tolerance
    history = []

    def publish():
        if args.actors == 'gpu':
            return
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
        u = torch.from_numpy(data['priv'][slot].reshape(total, PRIV)).to(device) if privileged else None
        a = torch.from_numpy(data['actions'][slot].reshape(total, ACTIONS)).to(device)
        old_log = torch.from_numpy(data['logp'][slot].reshape(total)).to(device)
        adv = torch.from_numpy(np.ascontiguousarray(advantages.reshape(total))).to(device)
        ret = torch.from_numpy(np.ascontiguousarray(returns.reshape(total))).to(device)
        loss = None
        for _ in range(args.epochs):
            for ids in torch.randperm(total, device=device).split(batch_size):
                dist, value = net(x[ids], q[ids], u[ids] if privileged else None)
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
        del x, q, u, a, old_log, adv, ret, loss
        return result

    rates = []
    try:
        publish()
        workers.start(0)
        workers.wait(pump)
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
            mean_reward = float(data['rewards'][slot].mean())
            episodes, wins, lifted, grasp_sum, unstable = data['stats'][slot].sum(0)
            history = (history + [(episodes, wins)])[-5:]
            seen, won = sum(h[0] for h in history), sum(h[1] for h in history)
            if tolerance > TOLERANCE + 1e-9 and seen >= 20 and won / seen >= .3:
                tolerance = max(TOLERANCE, tolerance * .85)  # curriculum: tighten the success box
                data['curriculum'][0] = tolerance
                history = []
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
                save_checkpoint(args, net, optimizer, update, settings, tolerance)
            now = time.perf_counter()
            # Final update has no next rollout wait: exclude it from throughput.
            rate = total / (now - previous) if more else float('nan')
            print(f'Update {update}: reward={mean_reward:.4f} '
                  f'successes={int(wins)}/{int(episodes)} lifted={int(lifted)}/{int(episodes)} '
                  f'grasp={grasp_sum / total:.3f} unstable={int(unstable)} tol={tolerance:.3f} loss={loss:.4f} '
                  f'seconds={now - previous:.2f} learn_seconds={learn_seconds:.2f} '
                  f'wait_seconds={wait_seconds:.2f} steps_per_second={rate:.1f}', flush=True)
            if more:
                rates.append(rate)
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
    cap = min(args.envs, os.cpu_count() or 1)
    candidates = sorted({n for n in (2, 4, 6, 8, 10, 12, 14, 16, cap) if 1 <= n <= cap})
    scratch = Path(tempfile.mkdtemp()) / 'benchmark.pt'

    def trial(envs, mode):
        run = copy.copy(args)
        run.envs, run.updates, run.viewer, run.checkpoint = envs, 4, False, scratch
        net = Policy(size, settings['privileged']).to(device)
        rates = train(run, net, torch.optim.Adam(net.parameters(), lr=args.lr, fused=(device == 'cuda')), device, 0, settings, mode)
        rate = statistics.median(rates[1:] or rates)  # first update still warms up
        print(f'>>> envs={envs} overlap={mode}: {rate:.0f} steps/s', flush=True)
        return rate

    results = {(n, overlap): trial(n, overlap) for n in candidates}
    best = max(results, key=results.get)
    if args.actors == 'numpy':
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
    p.add_argument('--envs', type=int, default=min(16, max(1, (os.cpu_count() or 2) - 2)),
                   help='Parallel MuJoCo processes for training (default: up to 16, reserving two cores; run the '
                        'benchmark mode to find the best value, usually ~performance cores)')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--horizon', type=int, default=400)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--viewer', action='store_true',
                   help='Watch actual training worker 0 (on macOS run with mjpython)')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--actors', choices=['gpu', 'numpy'], default='gpu',
                   help='Batch actor inference on the learner device; numpy keeps independent CPU actors')
    p.add_argument('--threads', type=int, default=None,
                   help='Learner CPU threads (default: 2). '
                        'Workers always use 1 thread each.')
    p.add_argument('--gpu-memory-fraction', type=float, default=0.,
                   help='CUDA allocator fraction of VRAM; 0 = uncapped (default)')
    p.add_argument('--batch-size', type=int, default=1024,
                   help='PPO minibatch size (effective size is capped by --steps times --envs)')
    p.add_argument('--overlap', choices=['auto', 'on', 'off'], default='auto',
                   help='Collect rollout k+1 while training on rollout k (one update stale). auto = on with CUDA')
    p.add_argument('--save-every', type=int, default=20,
                   help='Checkpoint every N updates (always at the end). Saving stalls the workers.')
    p.add_argument('--render-quality', choices=['auto', 'fast', 'full'], default='auto')
    p.add_argument('--image-size', type=int, default=None,
                   help='Square camera resolution (default 64, or the checkpoint value). Try 48 or 32 for speed.')
    p.add_argument('--timestep', type=float, default=None,
                   help='Override the MuJoCo timestep (changes dynamics; default: from the XML)')
    p.add_argument('--fast-physics', action=argparse.BooleanOptionalAction, default=None,
                   help='Cap solver iterations at 20 and disable noslip. Default: off (it made the small '
                        'object blow up with QACC warnings); a resumed checkpoint keeps its own setting')
    p.add_argument('--reward', choices=['auto', 'original', 'staged', 'grasp'], default='auto',
                   help='Reward shaping (see top of file). Default: grasp for new runs, the checkpoint\'s own '
                        'when resuming (old checkpoints: original)')
    p.add_argument('--privileged-critic', action=argparse.BooleanOptionalAction, default=None,
                   help='Critic also sees simulator state (object pose, target, jaw). Default: on for new runs; '
                        'old checkpoints were trained without it')
    p.add_argument('--tol-start', type=float, default=.10,
                   help='Initial success tolerance (m); tightens x0.85 whenever success rate passes 30%% '
                        'until it reaches 0.04. Set 0.04 to disable the curriculum.')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'models/closed_loop_rtx6000.pt')
    args = p.parse_args()
    counts = [args.updates, args.steps, args.epochs, args.episodes, args.horizon, args.batch_size,
              args.envs, args.save_every]
    if args.threads is not None:
        counts.append(args.threads)
    if min(counts) < 1 or args.steps < 2:
        p.error('counts must be positive and --steps must be at least 2')
    if not 0 <= args.gpu_memory_fraction <= 1:
        p.error('--gpu-memory-fraction must be between 0 and 1')
    if args.tol_start < TOLERANCE:
        p.error('--tol-start must be at least 0.04')
    if args.viewer and args.mode != 'train':
        p.error('--viewer currently supports train mode')
    torch.manual_seed(args.seed)

    available = torch.cuda.is_available()
    if args.mode != 'evaluate' and args.device != 'cpu' and not available:
        p.error('CUDA unavailable. Install a CUDA-enabled PyTorch build on the NVIDIA machine; '
                'use --device cpu only for local validation.')
    device = 'cuda' if available and args.device != 'cpu' and args.mode != 'evaluate' else 'cpu'
    overlap = args.mode != 'evaluate' and (args.overlap == 'on' or (args.overlap == 'auto' and device == 'cuda'))
    if args.actors == 'gpu':
        if args.overlap == 'on':
            p.error('--actors gpu requires --overlap auto or off')
        overlap = False
    threads = args.threads or 2
    torch.set_num_threads(threads)
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.gpu_memory_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
        print(f'GPU: {torch.cuda.get_device_name()}', flush=True)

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
    privileged = args.privileged_critic if args.privileged_critic is not None else (
        saved.get('privileged', False) if state else True)
    if state and privileged != saved.get('privileged', False):
        p.error('checkpoint critic layout differs: it was trained '
                + ('with' if saved.get('privileged', False) else 'without') + ' --privileged-critic')
    reward = args.reward if args.reward != 'auto' else (saved.get('reward', 'original') if state else 'grasp')
    tolerance = saved.get('tolerance', args.tol_start) if (state and args.resume) else args.tol_start
    settings = dict(quality=quality, size=size, reward=reward, privileged=privileged, tolerance=tolerance,
                    physics=dict(
                        timestep=args.timestep if args.timestep is not None else saved.get('timestep'),
                        fast=bool(args.fast_physics if args.fast_physics is not None
                                  else (saved.get('fast_physics', False) if state else False))))

    if args.mode != 'evaluate':
        check_task()
    if args.mode == 'benchmark':
        benchmark(args, device, settings, overlap)
        return
    net = Policy(size, privileged).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, fused=(device == 'cuda'))
    first = 0
    if state:
        net.load_state_dict(state['policy'])
        if args.resume:
            optimizer.load_state_dict(state['optimizer'])
            first = state['update']
    print(f'Learner={device}; actors={args.actors}; learner_threads={threads}; rendering={quality}; '
          f'image={size}x{size}; overlap={overlap}; reward={reward}; privileged_critic={privileged}; '
          f'tolerance={tolerance:.3f}; physics={settings["physics"]}; '
          f'GPU memory fraction={args.gpu_memory_fraction} (0=uncapped); '
          f'envs={args.envs if args.mode == "train" else 1}; rollout_per_env={args.steps}; '
          f'minibatch={min(args.batch_size, args.steps * args.envs)}; epochs={args.epochs}', flush=True)

    if args.mode == 'evaluate':
        evaluate(args, net, settings)
    else:
        train(args, net, optimizer, device, first, settings, overlap)


if __name__ == '__main__':
    mp.freeze_support()
    main()
