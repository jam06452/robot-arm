"""Closed-loop RGB + proprioception PPO. No demonstrations, IK or motion phases."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
import mujoco
import torch
from torch import nn
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parent.parent


class Environment:
    def __init__(self, seed=0, horizon=400, render_quality="fast"):
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = 64
        self.model.vis.global_.offheight = 64
        if render_quality == 'fast':
            self.model.vis.quality.offsamples = 0
        self.renderer = mujoco.Renderer(self.model, 64, 64)
        if render_quality == 'fast':
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                self.renderer.scene.flags[flag] = False
        joints = self.model.actuator_trnid[:, 0]
        self.qa = self.model.jnt_qposadr[joints]
        self.va = self.model.jnt_dofadr[joints]
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.frame_skip = max(1, round(.05 / self.model.opt.timestep))
        self.horizon = horizon
        self.object_q = int(self.model.joint('table_free').qposadr[0])
        self.object_v = int(self.model.joint('table_free').dofadr[0])
        mesh = int(self.model.geom('table').dataid[0])
        first, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
        self.vertices = self.model.mesh_vert[first:first + count].copy()

    def observe(self):
        self.renderer.update_scene(self.data, camera='overhead')
        rgb = self.renderer.render().transpose(2, 0, 1)
        proprio = np.r_[2 * (self.data.qpos[self.qa] - self.low) / (self.high - self.low) - 1,
                        self.data.qvel[self.va],
                        2 * (self.data.ctrl - self.low) / (self.high - self.low) - 1]
        return rgb, proprio.astype(np.float32)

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
        self.model.site('placement_target').pos[:2] = self.target
        mujoco.mj_forward(self.model, self.data)
        self.steps = self.stable = 0
        self.lifted = False
        self.previous_potential = self.potential()
        return self.observe()

    def potential(self):
        obj = self.data.body('table_object').xpos
        hand = (self.data.geom('fixed_jaw_sph_tip1').xpos + self.data.geom('moving_jaw_sph_tip1').xpos) / 2
        reach = np.exp(-20 * np.linalg.norm(hand - (obj + [0, 0, .016])))
        lift = np.clip(obj[2] / .06, 0, 1)
        near = np.exp(-15 * np.linalg.norm(obj[:2] - self.target))
        return float(reach + lift + 2 * near)

    def step(self, raw_action):
        # Bounded target increments, identical semantics for arm and gripper.
        self.data.ctrl[:] = np.clip(self.data.ctrl + .10 * np.tanh(raw_action), self.low, self.high)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1
        finite = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        if not finite:
            raise RuntimeError('Non-finite physics state')
        obj = self.data.body('table_object')
        self.lifted |= obj.xpos[2] > .05
        geom = self.data.geom('table')
        vertices = self.vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
        inside = np.all(np.abs(vertices[:, :2] - self.target) <= .04)
        touching = False
        table_geom = self.model.geom('table').id
        for contact in self.data.contact:
            if table_geom in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == table_geom else contact.geom1
                touching |= self.model.geom_bodyid[other] != 0
        placed = (self.lifted and inside and obj.xmat.reshape(3, 3)[2, 2] > .98
                  and abs(obj.xpos[2]) < .003 and not touching
                  and np.linalg.norm(self.data.qvel[self.object_v:self.object_v + 6]) < .01)
        self.stable = self.stable + 1 if placed else 0
        success = self.stable >= 10
        potential = self.potential()
        reward = .99 * potential - self.previous_potential - .001 + 20 * success
        self.previous_potential = potential
        # Fixed-horizon episodes are terminal task failures, not rollout truncations.
        done = success or self.steps >= self.horizon
        return self.observe(), float(reward), bool(done), bool(success)

    def close(self):
        self.renderer.close()


def snapshot(env):
    return dict(qpos=env.data.qpos.copy(), qvel=env.data.qvel.copy(),
                ctrl=env.data.ctrl.copy(), time=float(env.data.time), target=env.target.copy())


class TrainingViewer:
    """Read-only mirror of worker zero, never a second policy rollout."""
    def __init__(self):
        import mujoco.viewer
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
        self.data = mujoco.MjData(self.model)
        self.handle = mujoco.viewer.launch_passive(self.model, self.data)
        with self.handle.lock():
            self.handle.cam.lookat[:] = [.20, 0., .08]
            self.handle.cam.distance = .65
            self.handle.cam.azimuth = 135
            self.handle.cam.elevation = -30
        self.last_frame = 0.

    def update(self, state):
        if not self.handle.is_running() or time.monotonic() - self.last_frame < 1 / 30:
            return
        with self.handle.lock():
            self.data.qpos[:] = state['qpos']
            self.data.qvel[:] = state['qvel']
            self.data.ctrl[:] = state['ctrl']
            self.data.time = state['time']
            self.model.site('placement_target').pos[:2] = state['target']
            mujoco.mj_forward(self.model, self.data)
        self.handle.sync()
        self.last_frame = time.monotonic()

    def close(self):
        self.handle.close()


def environment_worker(connection, seed, horizon, quality, watched=False):
    """Own all MuJoCo and graphics state inside a spawned process."""
    env = None
    try:
        torch.set_num_threads(1)
        env = Environment(seed, horizon, quality)
        while True:
            command, action = connection.recv()
            if command == 'close':
                break
            if command == 'reset':
                result = env.reset()
            elif command == 'step':
                obs, reward, done, success = env.step(action)
                result = (env.reset() if done else obs, reward, done, success)
            else:
                raise ValueError(f'Unknown worker command: {command}')
            connection.send(('ok', (result, snapshot(env)) if watched else result))
    except EOFError:
        pass
    except BaseException:
        import traceback
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class ParallelEnvironments:
    def __init__(self, count, seed, horizon, quality, viewer=False):
        import multiprocessing as mp
        self.connections, self.processes = [], []
        self.viewer = TrainingViewer() if viewer else None
        context = mp.get_context('spawn')  # Never fork an initialized Metal/OpenGL runtime.
        try:
            for index in range(count):
                parent, child = context.Pipe()
                process = context.Process(target=environment_worker,
                                          args=(child, seed + index, horizon, quality, viewer and index == 0), daemon=True)
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
        except BaseException:
            self.close()
            raise

    def receive(self, connection):
        if not connection.poll(60):
            raise RuntimeError('MuJoCo worker timed out after 60 seconds')
        try:
            status, result = connection.recv()
        except EOFError as error:
            raise RuntimeError('MuJoCo worker exited unexpectedly') from error
        if status != 'ok':
            raise RuntimeError(f'MuJoCo worker failed:\n{result}')
        if self.viewer is not None and connection is self.connections[0]:
            result, state = result
            self.viewer.update(state)
        return result

    @staticmethod
    def stack(observations):
        return tuple(np.stack(parts) for parts in zip(*observations))

    def reset(self):
        for connection in self.connections:
            connection.send(('reset', None))
        return self.stack([self.receive(c) for c in self.connections])

    def step(self, actions):
        if len(actions) != len(self.connections):
            raise ValueError('Expected one action per environment')
        for connection, action in zip(self.connections, actions):
            connection.send(('step', action))
        observations, rewards, dones, successes = zip(*(self.receive(c) for c in self.connections))
        return self.stack(observations), np.asarray(rewards), np.asarray(dones), np.asarray(successes)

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
        if self.viewer is not None:
            self.viewer.close()


def generalized_advantages(rewards, dones, values, bootstrap):
    """Time-major [T, N]; never propagate across environments or terminals."""
    advantages = torch.zeros_like(values)
    gae = torch.zeros_like(bootstrap)
    next_value = bootstrap
    for t in reversed(range(len(rewards))):
        mask = 1. - dones[t].float()
        delta = rewards[t] + .99 * next_value * mask - values[t]
        gae = delta + .99 * .95 * mask * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(nn.Conv2d(3, 16, 5, 2), nn.ReLU(),
                                    nn.Conv2d(16, 32, 3, 2), nn.ReLU(),
                                    nn.Conv2d(32, 32, 3, 2), nn.ReLU(), nn.Flatten())
        self.trunk = nn.Sequential(nn.Linear(32 * 6 * 6 + 18, 128), nn.Tanh())
        self.actor = nn.Linear(128, 6)
        self.critic = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((6,), -.5))
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, rgb, proprio):
        features = self.trunk(torch.cat([self.vision(rgb.float() / 255), proprio], dim=-1))
        return Normal(self.actor(features), self.log_std.clamp(-5, 1).exp()), self.critic(features).squeeze(-1)


def tensors(observation):
    return tuple(torch.as_tensor(x)[None] for x in observation)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['train', 'evaluate'])
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--steps', type=int, default=256,
                   help='Control steps per environment before each PPO update')
    p.add_argument('--envs', type=int, default=min(8, os.cpu_count() or 1), help='Parallel MuJoCo processes for training')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--horizon', type=int, default=400)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--viewer', action='store_true',
                   help='Watch actual training worker 0 (on macOS run with mjpython)')
    p.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1,
                   help='CPU compute threads (default: all logical cores)')
    p.add_argument('--gpu-memory-fraction', type=float, default=0.,
                   help='MPS allocator limit relative to recommended working set; 0 = uncapped (default)')
    p.add_argument('--batch-size', type=int, default=256,
                   help='PPO minibatch size (effective size is capped by --steps times --envs)')
    p.add_argument('--render-quality', choices=['auto', 'fast', 'full'], default='auto')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'models/closed_loop_policy.pt')
    args = p.parse_args()
    if min(args.updates, args.steps, args.epochs, args.episodes, args.horizon, args.threads, args.batch_size, args.envs) < 1 or args.steps < 2:
        p.error('counts must be positive and --steps must be at least 2')
    if not 0 <= args.gpu_memory_fraction <= 2:
        p.error('--gpu-memory-fraction must be between 0 and 2')
    if args.viewer and args.mode != 'train':
        p.error('--viewer currently supports train mode')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    available = torch.backends.mps.is_available()
    if args.device == 'mps' and not available:
        p.error('MPS unavailable in this process. Run with access to the macOS graphics session.')
    device = 'mps' if available and args.device != 'cpu' else 'cpu'
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(args.gpu_memory_fraction)
    # CPU inference avoids a GPU round trip on every control tick.
    net = Policy().to(device)
    actor = Policy() if device == 'mps' else net
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    first = 0
    state = None
    if args.resume or args.mode == 'evaluate':
        state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
        net.load_state_dict(state['policy'])
        if args.resume:
            optimizer.load_state_dict(state['optimizer'])
            first = state['update']
    if args.render_quality == 'auto':
        args.render_quality = state.get('render_quality', 'full') if state else 'fast'
    print(f'Learner={device}; actor=cpu; threads={args.threads}; rendering={args.render_quality}; '
          f'GPU memory fraction={args.gpu_memory_fraction} (0=uncapped); '
          f'envs={args.envs if args.mode == "train" else 1}; rollout_per_env={args.steps}; '
          f'minibatch={min(args.batch_size, args.steps * args.envs)}; epochs={args.epochs}', flush=True)
    if actor is not net:
        actor.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
    env = (ParallelEnvironments(args.envs, args.seed, args.horizon, args.render_quality, viewer=args.viewer)
           if args.mode == 'train' else Environment(args.seed, args.horizon, args.render_quality))
    total_steps = args.steps * args.envs
    try:
        obs = env.reset()
        if args.mode == 'evaluate':
            wins = 0
            for episode in range(args.episodes):
                done = False
                while not done:
                    with torch.no_grad():
                        dist, _ = actor(*tensors(obs))
                    obs, _, done, success = env.step(dist.mean[0].numpy())
                wins += success
                print(f'Episode {episode + 1}: success={success}', flush=True)
                obs = env.reset()
            print(f'Success: {wins}/{args.episodes}')
            return
        for update in range(first, first + args.updates):
            started = time.perf_counter()
            if actor is not net:
                actor.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
            images = np.empty((args.steps, args.envs, 3, 64, 64), dtype=np.uint8)
            proprio = np.empty((args.steps, args.envs, 18), dtype=np.float32)
            actions, logs, values, rewards, dones = [], [], [], [], []
            wins = episodes = 0
            for step in range(args.steps):
                with torch.no_grad():
                    dist, value = actor(*(torch.from_numpy(part) for part in obs))
                    action = dist.sample()
                    log = dist.log_prob(action).sum(-1)
                images[step] = obs[0]; proprio[step] = obs[1]; actions.append(action)
                logs.append(log); values.append(value)
                obs, reward, done, success = env.step(action.numpy())
                rewards.append(reward); dones.append(done)
                episodes += int(done.sum())
                wins += int(success.sum())
            with torch.no_grad():
                _, bootstrap = actor(*(torch.from_numpy(part) for part in obs))
            rollout_seconds = time.perf_counter() - started
            values = torch.stack(values)
            advantages = generalized_advantages(torch.tensor(np.stack(rewards), dtype=torch.float32),
                                                 torch.tensor(np.stack(dones)), values, bootstrap)
            returns = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            x, q = torch.from_numpy(images.reshape(total_steps, 3, 64, 64)), torch.from_numpy(proprio.reshape(total_steps, 18))
            a, old_log = torch.stack(actions).reshape(total_steps, 6), torch.stack(logs).reshape(total_steps)
            advantages, returns = advantages.flatten(), returns.flatten()
            x, q, a, old_log, advantages, returns = (
                tensor.to(device) for tensor in (x, q, a, old_log, advantages, returns))
            for _ in range(args.epochs):
                for ids in torch.randperm(total_steps, device=device).split(args.batch_size):
                    dist, value = net(x[ids], q[ids])
                    ratio = (dist.log_prob(a[ids]).sum(-1) - old_log[ids]).exp()
                    policy_loss = -torch.minimum(ratio * advantages[ids], ratio.clamp(.8, 1.2) * advantages[ids]).mean()
                    loss = policy_loss + .5 * (value - returns[ids]).square().mean() - .001 * dist.entropy().sum(-1).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite training loss')
                    optimizer.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), .5)
                    optimizer.step()
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.checkpoint.with_suffix('.tmp')
            torch.save(dict(policy={k: v.detach().cpu() for k, v in net.state_dict().items()}, optimizer=optimizer.state_dict(), update=update + 1,
                            seed=args.seed, horizon=args.horizon, render_quality=args.render_quality,
                            rollout_steps=args.steps, envs=args.envs, batch_size=args.batch_size, epochs=args.epochs), temporary)
            temporary.replace(args.checkpoint)
            print(f'Update {update + 1}: reward={np.mean(rewards):.4f} successes={wins}/{episodes} '
                  f'loss={loss.item():.4f} seconds={time.perf_counter() - started:.2f} '
                  f'rollout_seconds={rollout_seconds:.2f} steps_per_second={total_steps / (time.perf_counter() - started):.1f}', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
