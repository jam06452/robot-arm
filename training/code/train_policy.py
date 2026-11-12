"""Learn eight arm waypoints from randomized successful physics demonstrations."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scripted_pick_place import Controller

ROOT = Path(__file__).resolve().parent.parent
CENTRE = np.array([.25, 0., .22, .10])


def network():
    return nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 40))


def sample(rng, radius):
    return CENTRE + rng.uniform(-radius, radius, 4)


def episode(controller, positions, policy=None, motion_time_scale=1.):
    with contextlib.redirect_stdout(io.StringIO()):
        return controller.run(start=positions[:2], target=positions[2:], policy=policy, motion_time_scale=motion_time_scale)


def collect(args):
    rng = np.random.default_rng(args.seed)
    controller = Controller()
    xs, ys = [], []
    for attempt in range(args.episodes):
        positions = sample(rng, args.radius)
        try:
            success = episode(controller, positions)
        except RuntimeError:
            success = False
        if success:
            xs.append(positions)
            ys.append(np.array(controller.waypoints).reshape(-1))
        if (attempt+1) % 20 == 0:
            print(f'{attempt+1} attempted; {len(xs)} successful', flush=True)
    if len(xs) < 20:
        raise RuntimeError('Too few successful demonstrations; increase episodes or reduce radius.')
    np.savez(args.dataset, x=xs, y=ys, radius=args.radius, seed=args.seed, attempts=args.episodes)
    print(f'Saved {len(xs)}/{args.episodes} successful demonstrations to {args.dataset}')


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    data = np.load(args.dataset)
    radius = float(data['radius'])
    x = torch.tensor((data['x']-CENTRE)/radius, dtype=torch.float32)
    y = torch.tensor(data['y'], dtype=torch.float32)
    order = torch.randperm(len(x))
    split = int(.85*len(x))
    training, validation = order[:split], order[split:]
    mean, scale = y[training].mean(0), y[training].std(0).clamp_min(.01)
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=.003)
    best = float('inf')
    for epoch in range(args.epochs):
        net.train()
        loss = ((net(x[training])-(y[training]-mean)/scale)**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            error = ((net(x[validation])*scale+mean-y[validation])**2).mean().item()
        if error < best:
            best = error
            torch.save(dict(weights=net.state_dict(), mean=mean, scale=scale, radius=radius,
                            centre=torch.tensor(CENTRE), dataset_seed=int(data['seed']),
                            validation_mse=best), args.checkpoint)
    print(f'Saved {args.checkpoint}; held-out waypoint RMSE {best**.5:.6f} radians')


def load(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = network()
    net.load_state_dict(state['weights'])
    net.eval()
    def predict(positions):
        with torch.no_grad():
            x = torch.tensor((positions-CENTRE)/state['radius'], dtype=torch.float32)
            return (net(x)*state['scale']+state['mean']).numpy().reshape(8,5)
    return predict, state


def evaluate(args):
    predict, state = load(args.checkpoint)
    if args.seed == state['dataset_seed']:
        raise ValueError('Use a different evaluation seed from the demonstration seed.')
    rng = np.random.default_rng(args.seed)
    c = Controller()
    results = []
    def run():
        for i in range(args.episodes):
            positions = sample(rng, state['radius'])
            success = episode(c, positions, predict(positions), state.get('motion_time_scale',1.))
            results.append(dict(start=positions[:2].tolist(), target=positions[2:].tolist(),
                                success=success, final=c.data.body('table_object').xpos.tolist()))
            print(f'Episode {i+1}: {"success" if success else "failure"}', flush=True)
    if args.viewer:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(c.model, c.data) as viewer:
            c.viewer = viewer
            run()
    else:
        run()
    report = dict(seed=args.seed, radius=state['radius'], successes=sum(r['success'] for r in results),
                  episodes=len(results), results=results)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(f"Success rate: {report['successes']}/{len(results)}; report: {args.report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['collect', 'train', 'evaluate'])
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--radius', type=float, default=.01, help='Independent XY offsets in metres')
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data'/'demonstrations.npz')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'models'/'pick_place_policy.pt')
    parser.add_argument('--report', type=Path, default=ROOT/'reports'/'evaluation.json')
    parser.add_argument('--viewer', action='store_true')
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 10000 if args.mode == 'evaluate' else 42
    if args.radius <= 0 or args.episodes <= 0 or args.epochs <= 0:
        parser.error('radius, episodes and epochs must be positive')
    {'collect': collect, 'train': train, 'evaluate': evaluate}[args.mode](args)

if __name__ == '__main__':
    main()
