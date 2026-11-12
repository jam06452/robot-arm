"""Overhead RGB perception plus goal-conditioned manipulation in a broad workspace."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from torch import nn
from scipy import ndimage
from scripted_pick_place import Controller

ROOT = Path(__file__).resolve().parent.parent
SIZE = 256
LOW = np.array([.19, -.13])
HIGH = np.array([.28, .13])
PARK = np.array([-1.5, -.5, .5, .5, 0., 1.])


def sample(rng):
    # Both objects use the same region; either may be on either side of the arm.
    for _ in range(1000):
        start, target = rng.uniform(LOW, HIGH, (2, 2))
        if np.linalg.norm(start-target) > .10:
            return start, target
    raise RuntimeError('Could not sample separated positions')


def network():
    return nn.Sequential(nn.Conv2d(3,16,3,padding=1), nn.ReLU(),
                         nn.Conv2d(16,16,3,padding=1), nn.ReLU(),
                         nn.Conv2d(16,3,1))


def prepare(c, start, target, table_yaw=0.):
    mujoco.mj_resetData(c.model,c.data)
    c.data.qpos[c.qadr] = PARK
    c.data.ctrl[:] = PARK
    address = c.model.joint('table_free').qposadr[0]
    c.data.qpos[address:address+2] = start
    c.data.qpos[address+3:address+7] = [np.cos(table_yaw/2),0,0,np.sin(table_yaw/2)]
    c.model.site('placement_target').pos[:2] = target
    mujoco.mj_forward(c.model,c.data)


def capture(renderer,c):
    renderer.disable_segmentation_rendering()
    renderer.update_scene(c.data,camera='overhead')
    return renderer.render().copy()


def collect(args):
    rng=np.random.default_rng(args.seed)
    c=Controller()
    images,labels=[],[]
    with mujoco.Renderer(c.model,SIZE,SIZE) as renderer:
        for i in range(args.samples):
            start,target=sample(rng)
            table_yaw=rng.uniform(-np.pi,np.pi)
            prepare(c,start,target,table_yaw)
            images.append(capture(renderer,c))
            renderer.enable_segmentation_rendering()
            renderer.update_scene(c.data,camera='overhead')
            seg=renderer.render()
            label=np.zeros((SIZE,SIZE),np.uint8)
            label[(seg[:,:,0]==c.model.geom('table').id)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))]=1
            label[(seg[:,:,0]==c.model.site('placement_target').id)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_SITE))]=2
            if (label==1).sum()<15 or (label==2).sum()<100:
                raise RuntimeError('Camera object occluded or missing')
            labels.append(label)
            if (i+1)%100==0: print(f'Rendered {i+1}',flush=True)
    np.savez_compressed(args.dataset,images=images,labels=labels,seed=args.seed)


def collect_motor(args):
    rng = np.random.default_rng(args.seed)
    c = Controller()
    xs, ys = [], []
    for i in range(args.samples):
        start, target = sample(rng)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                success = c.run(start=start, target=target, table_yaw=rng.uniform(-np.pi,np.pi))
        except RuntimeError:
            success = False
        if success:
            xs.append(np.r_[start, target])
            ys.append(np.array(c.waypoints).reshape(-1))
        if (i+1)%50==0: print(f'Motor demonstrations: {len(xs)}/{i+1}',flush=True)
    if len(xs)<20: raise RuntimeError('Insufficient successful motor demonstrations')
    np.savez(ROOT/'data'/'wide_demonstrations.npz', x=xs, y=ys, radius=.13, seed=args.seed, attempts=args.samples)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'mps':
        if not torch.backends.mps.is_available(): raise RuntimeError('MPS is unavailable; use --device cpu')
        torch.mps.set_per_process_memory_fraction(.5)
    print(f'Vision training: {device}, microbatch {args.batch_size}, effective batch {args.batch_size*args.accumulate}',flush=True)
    data=np.load(args.dataset)
    x=torch.tensor(data['images'].transpose(0,3,1,2),dtype=torch.uint8)
    y=torch.tensor(data['labels'],dtype=torch.uint8)
    order=torch.randperm(len(x)); split=int(.85*len(x)); train_ids,val_ids=order[:split],order[split:]
    net=network().to(device); opt=torch.optim.Adam(net.parameters(),lr=.002)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor([1.,20.,3.],device=device))
    best=float('inf')
    for epoch in range(args.epochs):
        net.train()
        batches = list(train_ids[torch.randperm(len(train_ids))].split(args.batch_size))
        opt.zero_grad()
        for batch_index, ids in enumerate(batches):
            rgb=x[ids].to(device=device,dtype=torch.float32)/255
            rgb=(rgb*torch.empty(len(ids),1,1,1,device=device).uniform_(.85,1.15)).clamp(0,1)
            group_start = (batch_index//args.accumulate)*args.accumulate
            group_size = min(args.accumulate,len(batches)-group_start)
            loss=loss_fn(net(rgb),y[ids].to(device=device,dtype=torch.long))/group_size
            loss.backward()
            if (batch_index+1)%args.accumulate==0 or batch_index+1==len(batches):
                opt.step();opt.zero_grad()
        net.eval()
        with torch.no_grad():
            val=np.mean([loss_fn(net(x[ids].to(device=device,dtype=torch.float32)/255),y[ids].to(device=device,dtype=torch.long)).item() for ids in val_ids.split(args.batch_size)])
        if val<best:
            best=val
            torch.save(dict(weights={k:v.cpu() for k,v in net.state_dict().items()},seed=int(data['seed']),size=SIZE,validation_loss=float(best)),args.checkpoint)
        print(f'Epoch {epoch+1}: validation loss {val:.5f}',flush=True)


def locate(rgb, net):
    # Only RGB enters the network. Calibration is fixed, not read from object state.
    with torch.no_grad():
        probabilities=net(torch.tensor(rgb.transpose(2,0,1).copy(),dtype=torch.float32)[None]/255).softmax(1)[0].numpy()
    positions=[]
    for cls,height in [(1,.013),(2,.0002)]:
        mask=probabilities.argmax(0)==cls
        components,count=ndimage.label(mask)
        if not count: raise RuntimeError('Camera did not detect table/target')
        counts=np.bincount(components.ravel());counts[0]=0
        component=components==counts.argmax()
        if component.sum()<10:raise RuntimeError('Camera detection too small')
        weights=probabilities[cls]*component
        rows,cols=np.indices(weights.shape)
        u=(cols*weights).sum()/weights.sum()+.5
        v=(rows*weights).sum()/weights.sum()+.5
        span=2*(.65-height)*np.tan(np.deg2rad(45/2))
        positions.append(np.array([.22+(u/SIZE-.5)*span, (.5-v/SIZE)*span]))
    return positions


def bank(args):
    """Cache RGB-derived observations once; physics workers do not render."""
    torch.set_num_threads(2)
    state=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    net=network();net.load_state_dict(state['weights']);net.eval()
    c=Controller();rng=np.random.default_rng(args.seed)
    truth,observed,yaws=[],[],[]
    with mujoco.Renderer(c.model,SIZE,SIZE) as renderer:
        for i in range(args.samples):
            start,target=sample(rng);table_yaw=rng.uniform(-np.pi,np.pi);prepare(c,start,target,table_yaw)
            seen=locate(capture(renderer,c),net)
            truth.append(np.r_[start,target]);observed.append(np.r_[seen[0],seen[1]]);yaws.append(table_yaw)
    import hashlib
    np.savez(args.bank,truth=truth,observed=observed,table_yaw=yaws,seed=args.seed,
             camera_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    print(f'Cached {len(truth)} RGB-derived observations in {args.bank}',flush=True)


def evaluate(args):
    torch.set_num_threads(2)
    state=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    if args.seed==state['seed']:raise ValueError('Evaluation seed must differ from training data seed')
    net=network();net.load_state_dict(state['weights']);net.eval()
    from train_policy import load as load_motor
    motor = None
    if not args.ik:
        motor, motor_state = load_motor(args.motor_checkpoint)
        if args.seed == motor_state['dataset_seed']:
            raise ValueError('Evaluation seed must differ from motor demonstrations')
    c=Controller();rng=np.random.default_rng(args.seed);results=[]
    def run(renderer):
        for i in range(args.samples):
            start,target=sample(rng);table_yaw=rng.uniform(-np.pi,np.pi);prepare(c,start,target,table_yaw)
            rgb=capture(renderer,c)
            if i==0:
                from PIL import Image
                Image.fromarray(rgb).save(ROOT/'reports'/'camera_observation.png')
            row=dict(start=start.tolist(),target=target.tolist(),table_yaw_degrees=float(np.degrees(table_yaw)))
            try:
                seen_start,seen_target=locate(rgb,net)
                row.update(predicted_start=seen_start.tolist(),predicted_target=seen_target.tolist(),
                           error_mm=(1000*np.linalg.norm(np.array([seen_start-start,seen_target-target]),axis=1)).tolist())
                # Inference receives camera estimates; actual coordinates are only reset/scoring inputs.
                with contextlib.redirect_stdout(io.StringIO()):
                    commands = None if motor is None else motor(np.r_[seen_start,seen_target])
                    success=c.run(start=start,target=target,observed_start=seen_start,observed_target=seen_target,policy=commands,motion_time_scale=1. if motor is None else motor_state.get('motion_time_scale',1.),table_yaw=table_yaw)
                row['success']=success
            except RuntimeError as error:
                row.update(success=False,error=str(error))
            results.append(row)
            print(f"Episode {i+1}: {'success' if row['success'] else 'failure'}; localization error mm: {row.get('error_mm', row.get('error'))}",flush=True)
    with mujoco.Renderer(c.model,SIZE,SIZE) as renderer:
        if args.viewer:
            from mujoco import viewer as viewer_module
            with viewer_module.launch_passive(c.model,c.data) as viewer:
                c.viewer=viewer;run(renderer)
        else:run(renderer)
    report=dict(seed=args.seed,controller='ik' if args.ik else 'learned',bounds=[LOW.tolist(),HIGH.tolist()],successes=sum(r['success'] for r in results),episodes=len(results),results=results)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f"Success: {report['successes']}/{len(results)}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['collect','collect-motor','bank','train','evaluate'])
    p.add_argument('--samples',type=int,default=300)
    p.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--accumulate',type=int,default=4)
    p.add_argument('--bank',type=Path,default=ROOT/'data'/'camera_bank_oriented.npz')
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--seed',type=int)
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--ik',action='store_true',help='Use scripted IK instead of the learned arm model for comparison')
    p.add_argument('--motor-checkpoint',type=Path,default=ROOT/'models'/'wide_motor_policy.pt')
    p.add_argument('--dataset',type=Path,default=ROOT/'data'/'camera_dataset.npz')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'models'/'camera_model.pt')
    p.add_argument('--report',type=Path,default=ROOT/'reports'/'camera_evaluation.json')
    a=p.parse_args()
    if a.seed is None:a.seed=10000 if a.mode=='evaluate' else 42
    if min(a.samples,a.epochs,a.batch_size,a.accumulate)<1:p.error('samples and epochs must be positive')
    {'collect':collect,'collect-motor':collect_motor,'bank':bank,'train':train,'evaluate':evaluate}[a.mode](a)

if __name__=='__main__':main()
