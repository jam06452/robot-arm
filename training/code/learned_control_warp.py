"""Batched CUDA physics, ray-traced RGB and PPO. See ../MUJOCO_WARP.md.

Requires the pinned MuJoCo Warp source in requirements-warp.txt on NVIDIA Linux.
No CPU simulation/render workers. Existing OpenGL checkpoints are not resumed.
"""
import argparse
import os
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Distribution, Normal

Distribution.set_default_validate_args(False)
ROOT = Path(__file__).resolve().parent.parent
ACTIONS, PROPRIO, PRIV = 6, 18, 22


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


class Policy(nn.Module):
    def __init__(self, size=64, privileged=False):
        super().__init__()
        self.privileged = privileged
        side = size
        for kernel in (5, 3, 3):
            side = (side - kernel) // 2 + 1
        if side < 1:
            raise ValueError(f'--image-size {size} is too small for the convolution stack')
        self.vision = nn.Sequential(nn.Conv2d(6, 16, 5, 2), nn.ReLU(),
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


def rotation(q):
    """MuJoCo/Warp wxyz quaternions to rotation matrices, preserving batch axes."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z), -1).reshape(*q.shape[:-1], 3, 3)


def world_rotation(data, tensor, index, *, geom=False):
    """Read old matrix or newer quaternion Warp layouts without copying to CPU."""
    prefix = 'geom_' if geom else ''
    matrix = getattr(data, prefix + 'xmat', None)
    if matrix is not None:
        # Releases expose either [world, entity, 9] or [world, entity, 3, 3].
        return tensor(matrix)[:, index].reshape(-1, 3, 3)
    quaternion = getattr(data, prefix + 'xquat', None)
    if quaternion is not None:
        return rotation(tensor(quaternion)[:, index])
    raise RuntimeError(f'Unsupported Warp Data layout: missing {prefix}xmat and {prefix}xquat')


def advantages(rewards, dones, values, bootstrap):
    out = torch.empty_like(rewards)
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(len(rewards))):
        following = bootstrap if t == len(rewards)-1 else values[t+1]
        live = (~dones[t]).float()
        delta = rewards[t] + .99 * following * live - values[t]
        carry = delta + .99 * .95 * live * carry
        out[t] = carry
    return out


def task_potential(obj, hand, target, lifted, grasp):
    distance = (hand - obj - obj.new_tensor([0., 0., .016])).norm(dim=-1)
    near_distance = (obj[:, :2] - target).norm(dim=-1)
    reach = .5 * torch.exp(-4 * distance) + .5 * torch.exp(-30 * distance)
    near = .5 * torch.exp(-4 * near_distance) + .5 * torch.exp(-25 * near_distance)
    lift = (obj[:, 2] / .06).clamp(0, 1)
    return reach + 1.5 * grasp * reach + torch.where(
        lifted, 3 + 4 * near + 4 * near * (1-lift), 3 * lift + .2 * near)


def build_model():
    spec = mujoco.MjSpec.from_file(str(ROOT / 'assets/robot_table.xml'))
    # The batch raycaster renders geoms, not sites. A mocap marker can vary per world.
    marker = spec.worldbody.add_body(name='warp_target', mocap=True, pos=[.22, .1, .0002])
    marker.add_geom(name='warp_target_visual', type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[.04, .04, .0002], rgba=[.1, .8, .3, 1], contype=0, conaffinity=0)
    model = spec.compile()
    model.site('placement_target').rgba[3] = 0
    return model


class Worlds:
    def __init__(self, args, wp, mjw):
        self.args, self.wp, self.mjw = args, wp, mjw
        self.n = args.envs
        self.host = h = build_model()
        h.opt.ls_iterations = args.ls_iterations
        self.model = mjw.put_model(h)
        self.model.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
        self.data = d = mjw.make_data(h, nworld=self.n, nconmax=args.contacts, njmax=args.constraints)
        self.tensor = lambda x: wp.to_torch(x)
        self.qpos, self.qvel, self.ctrl = map(self.tensor, (d.qpos, d.qvel, d.ctrl))
        self.qa = torch.as_tensor(h.jnt_qposadr[h.actuator_trnid[:, 0]], device='cuda', dtype=torch.long)
        self.va = torch.as_tensor(h.jnt_dofadr[h.actuator_trnid[:, 0]], device='cuda', dtype=torch.long)
        self.low = torch.tensor(h.actuator_ctrlrange[:, 0], device='cuda', dtype=torch.float32)
        self.high = torch.tensor(h.actuator_ctrlrange[:, 1], device='cuda', dtype=torch.float32)
        self.obj = h.body('table_object').id
        self.geom = h.geom('table').id
        self.jaws = [h.geom(name).id for name in ('fixed_jaw_sph_tip1', 'moving_jaw_sph_tip1')]
        self.bodies = torch.tensor(h.geom_bodyid, device='cuda', dtype=torch.long)
        self.jaw_bodies = [int(h.geom_bodyid[i]) for i in self.jaws]
        self.oq = int(h.joint('table_free').qposadr[0])
        self.ov = int(h.joint('table_free').dofadr[0])
        self.marker = int(h.body('warp_target').mocapid[0])
        self.vertices = torch.tensor(hull_vertices(h, int(h.geom('table').dataid[0])), device='cuda')
        self.target = torch.zeros(self.n, 2, device='cuda')
        self.steps = torch.zeros(self.n, device='cuda', dtype=torch.long)
        self.stable = torch.zeros_like(self.steps)
        self.lifted = torch.zeros(self.n, device='cuda', dtype=torch.bool)
        self.previous = torch.zeros(self.n, device='cuda')
        self.last_done_lifted = torch.zeros(self.n, device='cuda', dtype=torch.bool)
        self.last_success = torch.zeros_like(self.last_done_lifted)
        self.last_bad = torch.zeros_like(self.last_done_lifted)
        self.tolerance = args.tol_start
        self.contact_ids = torch.arange(d.contact.geom.shape[0], device='cuda')
        self.rc = mjw.create_render_context(h, nworld=self.n, cam_res=(args.image_size, args.image_size),
                                           cam_active=['overhead', 'oblique'], render_rgb=True, render_depth=False,
                                           use_shadows=False, use_textures=True)
        self.cameras = [h.camera(name).id for name in ('overhead', 'oblique')]
        self.rgb = [wp.zeros((self.n, args.image_size, args.image_size), dtype=wp.vec3) for _ in self.cameras]
        self.frame_skip = max(1, round(.05 / h.opt.timestep))
        self.physics_graph = None
        self.render_graph = None
        self.reset(torch.ones(self.n, device='cuda', dtype=torch.bool))
        print('Compiling Warp physics and rendering; first startup can take several minutes.', flush=True)
        # Warm all kernels before capture; the warmup simulation is discarded.
        self.physics()
        self.render()
        if not args.no_graph:
            with wp.ScopedCapture(stream=wp.get_stream()) as capture:
                for _ in range(self.frame_skip):
                    mjw.step(self.model, d)
                mjw.forward(self.model, d)
            self.physics_graph = capture.graph
            with wp.ScopedCapture(stream=wp.get_stream()) as capture:
                self.render()
            self.render_graph = capture.graph
        self.reset(torch.ones(self.n, device='cuda', dtype=torch.bool))

    def contacts(self):
        d = self.data
        geoms = self.tensor(d.contact.geom).long()
        world = self.tensor(d.contact.worldid).long()
        valid = (self.contact_ids < self.tensor(d.nacon)[0]) & (world >= 0) & (world < self.n)
        valid &= (geoms[:, 0] == self.geom) | (geoms[:, 1] == self.geom)
        other = torch.where(geoms[:, 0] == self.geom, geoms[:, 1], geoms[:, 0])
        valid &= (other >= 0) & (other < len(self.bodies))
        body = self.bodies[other.clamp(0, len(self.bodies)-1)]
        index = world.clamp(0, self.n-1)
        flags = []
        for condition in (body == self.jaw_bodies[0], body == self.jaw_bodies[1], body != 0):
            count = torch.zeros(self.n, device='cuda', dtype=torch.long)
            count.scatter_add_(0, index, (valid & condition).long())
            flags.append(count > 0)
        return .5 * (flags[0].float() + flags[1].float()), flags[2]

    def potential(self):
        obj = self.tensor(self.data.xpos)[:, self.obj]
        hand = self.tensor(self.data.geom_xpos)[:, self.jaws].mean(1)
        grasp, touching = self.contacts()
        return task_potential(obj, hand, self.target, self.lifted, grasp), grasp, touching

    def reset(self, mask):
        # Only called at actual episode boundaries. Explicit shared stream orders Torch and Warp.
        self.mjw.reset_data(self.model, self.data, self.wp.from_torch(mask))
        count = int(mask.sum())
        start = torch.empty(count, 2, device='cuda')
        target = torch.empty_like(start)
        pending = torch.ones(count, device='cuda', dtype=torch.bool)
        low, span = start.new_tensor([.19, -.13]), start.new_tensor([.09, .26])
        while pending.any():
            n = int(pending.sum())
            start[pending] = low + torch.rand(n, 2, device='cuda') * span
            target[pending] = low + torch.rand(n, 2, device='cuda') * span
            pending = (start-target).norm(dim=1) <= .10
        pose = self.ctrl.new_tensor([-1.5, -.5, .5, .5, 0., 1.])
        ids = torch.where(mask)[0]
        self.qpos[ids[:, None], self.qa] = pose
        self.ctrl[mask] = pose
        self.qpos[mask, self.oq:self.oq+2] = start
        yaw = torch.rand(count, device='cuda') * (2*np.pi) - np.pi
        quat = torch.zeros(count, 4, device='cuda')
        quat[:, 0], quat[:, 3] = torch.cos(yaw/2), torch.sin(yaw/2)
        self.qpos[mask, self.oq+3:self.oq+7] = quat
        self.target[mask] = target
        self.tensor(self.data.mocap_pos)[mask, self.marker, :2] = target
        self.steps[mask] = 0
        self.stable[mask] = 0
        self.lifted[mask] = False
        self.mjw.forward(self.model, self.data)
        self.previous[mask] = self.potential()[0][mask]

    def physics(self):
        if self.physics_graph is not None:
            self.wp.capture_launch(self.physics_graph)
        else:
            for _ in range(self.frame_skip):
                self.mjw.step(self.model, self.data)
            self.mjw.forward(self.model, self.data)

    def render(self):
        self.mjw.refit_bvh(self.model, self.data, self.rc)
        self.mjw.render(self.model, self.data, self.rc)
        for camera, rgb in zip(self.cameras, self.rgb):
            self.mjw.get_rgb(self.rc, camera, rgb)

    def observe(self):
        if self.render_graph is None:
            self.render()
        else:
            self.wp.capture_launch(self.render_graph)
        rgb = torch.cat([(self.tensor(image) * 255).round().clamp(0, 255).to(torch.uint8)
                         for image in self.rgb], dim=-1)
        q = torch.cat(((self.qpos[:, self.qa]-self.low)*2/(self.high-self.low)-1,
                       self.qvel[:, self.va], (self.ctrl-self.low)*2/(self.high-self.low)-1), -1)
        obj = self.tensor(self.data.xpos)[:, self.obj]
        rot = world_rotation(self.data, self.tensor, self.obj)
        hand = self.tensor(self.data.geom_xpos)[:, self.jaws].mean(1)
        priv = torch.cat((obj*5, rot.flatten(1), self.qvel[:, self.ov:self.ov+3],
                          self.target*5, hand*5, self.lifted[:, None].float(),
                          self.steps[:, None].float()/self.args.horizon), -1)
        return rgb, q, priv

    def step(self, action):
        self.ctrl.copy_((self.ctrl + .10 * action.tanh()).clamp(self.low, self.high))
        before = self.tensor(self.data.time).clone()
        self.physics()
        if self.args.check_capacity:
            self.check_capacity()  # Check before any terminal reset can clear overflow flags.
        self.steps += 1
        obj = self.tensor(self.data.xpos)[:, self.obj]
        self.lifted |= obj[:, 2] > .05
        potential, grasp, touching = self.potential()
        upright = world_rotation(self.data, self.tensor, self.obj)[:, 2, 2] > .98
        gr = world_rotation(self.data, self.tensor, self.geom, geom=True)
        xy = torch.einsum('vj,nij->nvi', self.vertices, gr[:, :2])
        xy += self.tensor(self.data.geom_xpos)[:, self.geom, None, :2]
        fits = (xy-self.target[:, None]).abs().amax(dim=(1, 2)) <= self.tolerance
        placed = (self.lifted & upright & (obj[:, 2].abs() < .003) & fits & ~touching
                  & (self.qvel[:, self.ov:self.ov+6].norm(dim=1) < .01))
        self.stable = torch.where(placed, self.stable+1, 0)
        success = self.stable >= 10
        bad = (~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
               | (self.tensor(self.data.time) < before + self.frame_skip*self.host.opt.timestep - 1e-5))
        success &= ~bad
        reward = torch.where(bad, -1., .99*potential-self.previous-.001+20*success)
        self.previous.copy_(potential)
        done = success | bad | (self.steps >= self.args.horizon)
        self.last_done_lifted.copy_(self.lifted & done)
        self.last_success.copy_(success)
        self.last_bad.copy_(bad & done)
        stats = torch.stack((done.sum(), success.sum(), (done & self.lifted & ~bad).sum(),
                             grasp.sum(), bad.sum()))
        if done.any():
            self.reset(done)
        return reward, done, stats

    def check_capacity(self):
        # Solver convergence limits are warnings, not truncated contact buffers.
        # Leave Warp's warnings enabled; never silence missing-contact errors.
        solver_limits = int(self.mjw.OverflowType.ITERATIONS | self.mjw.OverflowType.LS_ITERATIONS)
        flags = self.tensor(self.data.overflow)
        if (flags & ~solver_limits).any():
            combined = 0
            for flag in flags.cpu().tolist():
                combined |= flag
            names = str(self.mjw.OverflowType(combined))
            raise RuntimeError(f'Warp physics buffer overflow ({names}, bits={combined:#x}): '
                               'inspect Warp warnings; increase --contacts/--constraints '
                               'when contact/constraint capacity is exceeded.')


def run(args):
    import warp as wp
    import mujoco_warp as mjw
    if not torch.cuda.is_available():
        raise RuntimeError('MuJoCo Warp training requires the remote NVIDIA machine and CUDA PyTorch.')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    wp.init()
    # Warp graph capture needs a Warp-owned stream, not an imported Torch stream.
    # Keep both wrappers alive and run both frameworks on that same CUDA stream.
    stream = wp.Stream(device=f'cuda:{torch.cuda.current_device()}')
    torch_stream = wp.stream_to_torch(stream)
    torch_stream.wait_stream(torch.cuda.current_stream())
    try:
        with wp.ScopedStream(stream), torch.cuda.stream(torch_stream):
            execute(args, wp, mjw)
    finally:
        # Finish outstanding work before releasing the owning Warp stream.
        torch_stream.synchronize()


def execute(args, wp, mjw):
    hub = None
    checkpoint_source = args.checkpoint
    if args.hf_repo:
        from huggingface_hub import HfApi, hf_hub_download
        hub = HfApi()
        if args.resume or args.mode == 'evaluate':
            # Remote is authoritative, even when a stale local checkpoint exists.
            checkpoint_source = hf_hub_download(
                repo_id=args.hf_repo, filename=args.hf_path, force_download=True)
        if args.mode == 'train':
            hub.create_repo(repo_id=args.hf_repo, private=True, exist_ok=True)
    elif args.mode == 'train':
        print('Local checkpoints only. On molab use --hf-repo USER/REPO to retain models after shutdown.', flush=True)
    state = torch.load(checkpoint_source, map_location='cpu', weights_only=True) if args.resume or args.mode == 'evaluate' else None
    if state and (state.get('backend') != 'mujoco-warp' or state['image_size'] != args.image_size):
        raise ValueError('Use a Warp checkpoint with matching --image-size; OpenGL images differ.')
    if state and state.get('camera_views') != ['overhead', 'oblique']:
        raise ValueError('This checkpoint uses a different camera setup. Start a new run without --resume.')
    if state and state['horizon'] != args.horizon:
        raise ValueError('Resume/evaluation must use the checkpoint horizon.')
    # Rollouts live in VRAM, not the 32 GB host RAM. Leave ample room for simulation,
    # raycaster acceleration structures, activations and optimizer workspace.
    rollout_bytes = args.steps * args.envs * (args.image_size**2*6 + (PROPRIO+PRIV+ACTIONS+3)*4 + 1)
    free, _ = torch.cuda.mem_get_info()
    if rollout_bytes > free * .5 and not args.allow_high_memory:
        raise ValueError('Rollout storage alone exceeds half of free VRAM; reduce --envs/--steps.')
    print(f'GPU={torch.cuda.get_device_name()}; worlds={args.envs}; '
          f'rollout={rollout_bytes/1024**3:.2f} GiB; CUDA graphs={not args.no_graph}', flush=True)
    env = Worlds(args, wp, mjw)
    if args.preview:
        from PIL import Image
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            views = env.observe()[0][0].cpu().numpy()
            frame = np.concatenate((views[:, :, :3], views[:, :, 3:]), axis=1)
        Image.fromarray(frame).save(args.preview)
        print(f'First-world camera preview: {args.preview}', flush=True)
    net = Policy(args.image_size, True).cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, fused=True)
    first = 0
    if state:
        net.load_state_dict(state['policy'])
        if args.resume:
            optimizer.load_state_dict(state['optimizer'])
            first = state['update']
            env.tolerance = state['tolerance']
    if args.mode == 'evaluate':
        env.tolerance = .04
        totals = torch.zeros(5, device='cuda')
        outcomes = torch.zeros(4, device='cuda', dtype=torch.long)  # success, timeout pre-lift, timeout post-lift, unstable
        recorded = min(args.envs, 16) if args.record_dir else 0
        frames = [[] for _ in range(recorded)]
        episode_ids = [0] * recorded
        if args.record_dir:
            from PIL import Image
            args.record_dir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for step in range(args.horizon):
                observation = env.observe()
                if recorded and step % 4 == 0:
                    rgb = observation[0][:recorded].cpu().numpy()
                    rgb = np.concatenate((rgb[..., :3], rgb[..., 3:]), axis=2)
                    for world, frame in enumerate(rgb):
                        frames[world].append(Image.fromarray(frame))
                dist, _ = net(*observation)
                _, _, stats = env.step(dist.mean)
                totals += stats
                done = env.last_success | env.last_bad | (env.steps == 0)
                outcomes[0] += env.last_success.sum()
                outcomes[3] += env.last_bad.sum()
                outcomes[2] += (done & ~env.last_success & ~env.last_bad & env.last_done_lifted).sum()
                outcomes[1] += (done & ~env.last_success & ~env.last_bad & ~env.last_done_lifted).sum()
                if recorded:
                    for world in torch.where(done[:recorded])[0].tolist():
                        success = bool(env.last_success[world].item())
                        unstable = bool(env.last_bad[world].item())
                        lifted = bool(env.last_done_lifted[world].item())
                        label = 'success' if success else 'unstable' if unstable else 'after_lift' if lifted else 'before_lift'
                        if frames[world]:
                            path = args.record_dir / f'world{world:02d}_episode{episode_ids[world]:02d}_{label}.gif'
                            frames[world][0].save(path, save_all=True, append_images=frames[world][1:],
                                                   duration=200, loop=0)
                        episode_ids[world] += 1
                        frames[world] = []
        print(f'Evaluation: episodes, successes, lifted, grasp sum, unstable = {totals.tolist()}')
        print('Episode outcomes: success={}, timeout_before_lift={}, timeout_after_lift={}, unstable={}'
              .format(*outcomes.tolist()))
        if recorded:
            print(f'Recorded evaluation GIFs in {args.record_dir}', flush=True)
        return
    T, N, S = args.steps, args.envs, args.image_size
    def buffer(*shape, dtype=torch.float32):
        return torch.empty((T, N, *shape), dtype=dtype, device='cuda')
    images = buffer(S, S, 6, dtype=torch.uint8)
    proprio, priv, actions = buffer(PROPRIO), buffer(PRIV), buffer(ACTIONS)
    rewards, dones, values, logp = buffer(), buffer(dtype=torch.bool), buffer(), buffer()
    history = []
    rates = []
    for k in range(args.updates):
        torch.cuda.synchronize()
        started = time.perf_counter()
        totals = torch.zeros(5, device='cuda')
        reward_total = torch.zeros((), device='cuda')
        with torch.no_grad():
            for t in range(T):
                rgb, q, u = env.observe()
                images[t], proprio[t], priv[t] = rgb, q, u
                dist, values[t] = net(rgb, q, u)
                actions[t] = dist.sample()
                logp[t] = dist.log_prob(actions[t]).sum(-1)
                rewards[t], dones[t], stats = env.step(actions[t])
                totals += stats
                reward_total += rewards[t].sum()
            _, bootstrap = net(*env.observe())
            adv = advantages(rewards, dones, values, bootstrap)
            ret = (adv+values).flatten()
            adv = ((adv-adv.mean())/(adv.std()+1e-8)).flatten()
        torch.cuda.synchronize()
        collected = time.perf_counter()
        x, q, u, a = (v.flatten(0, 1) for v in (images, proprio, priv, actions))
        for _ in range(args.epochs):
            for ids in torch.randperm(T*N, device='cuda').split(args.batch_size):
                dist, value = net(x[ids], q[ids], u[ids])
                ratio = (dist.log_prob(a[ids]).sum(-1)-logp.flatten()[ids]).exp()
                loss = (-torch.minimum(ratio*adv[ids], ratio.clamp(.8, 1.2)*adv[ids]).mean()
                        + .5*(value-ret[ids]).square().mean() - .001*dist.entropy().sum(-1).mean())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
                optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite PPO loss')
        episodes, wins, lifted, grasp, unstable = totals.tolist()
        mean_reward = (reward_total / (T * N)).item()
        history = (history+[(episodes, wins)])[-5:]
        seen, won = map(sum, zip(*history))
        if seen >= 20 and won/seen >= .3:
            env.tolerance = max(.04, env.tolerance*.85)
            history = []
        rate = T*N/elapsed
        rates.append(rate)
        update = first+k+1
        print(f'Update {update}: reward={mean_reward:.4f} '
              f'successes={int(wins)}/{int(episodes)} lifted={int(lifted)}/{int(episodes)} '
              f'grasp={grasp/(T*N):.3f} unstable={int(unstable)} tol={env.tolerance:.3f} '
              f'loss={loss.item():.4f} steps/s={rate:.1f} collect={collected-started:.2f}s '
              f'learn={elapsed-(collected-started):.2f}s', flush=True)
        if args.mode == 'train' and (update % args.save_every == 0 or k+1 == args.updates):
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.checkpoint.with_suffix('.tmp')
            torch.save(dict(backend='mujoco-warp', camera_views=['overhead', 'oblique'],
                            policy=net.state_dict(), optimizer=optimizer.state_dict(),
                            update=update, image_size=S, horizon=args.horizon, tolerance=env.tolerance,
                            args={key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}), temporary)
            temporary.replace(args.checkpoint)
            if hub is not None:
                # Synchronous: never report a durable save before the commit completes.
                try:
                    commit = hub.upload_file(
                        repo_id=args.hf_repo, path_or_fileobj=str(args.checkpoint),
                        path_in_repo=args.hf_path, commit_message=f'Training update {update}')
                except Exception as exc:
                    raise RuntimeError(
                        f'Remote checkpoint upload failed at update {update}; local copy is at '
                        f'{args.checkpoint}. Upload it before shutting down molab.') from exc
                print(f'Checkpoint persisted: {commit.commit_url}', flush=True)
    if args.mode == 'benchmark':
        print(f'Median after warmup: {np.median(rates[1:] or rates):.1f} steps/s; '
              f'--envs {N} --steps {T} --batch-size {args.batch_size}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['train', 'benchmark', 'evaluate'])
    for name, default in [('envs', 128), ('steps', 128), ('updates', 1000), ('epochs', 4),
                          ('batch-size', 1024), ('image-size', 128), ('horizon', 400),
                          ('contacts', 128), ('constraints', 512), ('ls-iterations', 50), ('save-every', 20)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--tol-start', type=float, default=.10)
    p.add_argument('--no-graph', action='store_true', help='Disable CUDA graph replay for debugging')
    p.add_argument('--check-capacity', action='store_true',
                   help='Check Warp buffer overflows every step (slower; debugging only)')
    p.add_argument('--allow-high-memory', action='store_true',
                   help='Allow rollout storage to exceed 50%% of currently free VRAM')
    p.add_argument('--preview', type=Path, help='Save first world RGB to a PNG for remote rendering verification')
    p.add_argument('--record-dir', type=Path, help='Save GIFs for completed episodes in the first 16 worlds')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--checkpoint', type=Path, default=ROOT/'models/closed_loop_warp_multiview.pt')
    p.add_argument('--hf-repo', default=os.environ.get('WARP_HF_REPO'),
                   help='Hugging Face model repo USER/REPO; also reads WARP_HF_REPO. Auth: HF_TOKEN')
    p.add_argument('--hf-path', default='closed_loop_warp_multiview.pt', help='Checkpoint filename inside the Hub repo')
    args = p.parse_args()
    if any(getattr(args, key.replace('-', '_')) < 1 for key in
           ('envs', 'steps', 'updates', 'epochs', 'batch-size', 'horizon', 'contacts', 'constraints', 'ls-iterations', 'save-every')):
        p.error('counts must be positive')
    if args.envs*args.steps < 2 or args.image_size < 17 or not .04 <= args.tol_start or not args.lr > 0:
        p.error('Need at least two rollout samples, image size >=17, tolerance >=.04 and positive lr')
    if args.mode == 'benchmark' and args.updates == 1000:
        args.updates = 4
    run(args)


if __name__ == '__main__':
    main()
