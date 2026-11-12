"""Batched genetic refinement of a camera-driven policy, with a live training viewer."""
import argparse
import json
import threading
import time
from pathlib import Path
import numpy as np
import mujoco
from mujoco.rollout import Rollout
import torch
from scripted_pick_place import Controller
from train_policy import load

ROOT=Path(__file__).resolve().parent.parent
DURATIONS=(1,3,2,3,3,3,2,3,2)
GRIPS=(1,1,-.17,-.17,-.17,-.17,1,1,1)


def timing(scales,model):
    durations=np.tile(np.array(DURATIONS,dtype=float),(len(scales),1))
    # Keep initialization and final settling fixed; evolve actual motion/gripper time.
    durations[:,1:8]*=np.asarray(scales)[:,None]
    steps=np.maximum(1,np.rint(durations/model.opt.timestep).astype(int))
    return steps,np.cumsum(steps,axis=1)-1


def controls(waypoints,model,scales=None):
    if scales is None:scales=np.ones(len(waypoints))
    steps,ends=timing(scales,model)
    q=np.empty((len(waypoints),9,6))
    q[:,:8,:5]=waypoints;q[:,8,:5]=waypoints[:,7];q[:,:,5]=GRIPS
    q=np.clip(q,model.actuator_ctrlrange[:,0],model.actuator_ctrlrange[:,1])
    output=np.empty((len(q),int(ends[:,-1].max()+1),6))
    for i in range(len(q)):
        offset=0
        for phase,n in enumerate(steps[i]):
            t=np.arange(1,n+1)/n;blend=(t*t*(3-2*t))[:,None]
            start=q[i,max(0,phase-1)]
            output[i,offset:offset+n]=start+(q[i,phase]-start)*blend
            offset+=n
        output[i,offset:]=q[i,-1]
    return output,q[:,0]


class Evaluator:
    def __init__(self,workers,batch):
        self.c=Controller();self.m=self.c.model
        self.data=[mujoco.MjData(self.m) for _ in range(workers)]
        self.pool=Rollout(nthread=workers)
        self.batch=batch
        self.spec=mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.state_size=mujoco.mj_stateSize(self.m,self.spec)
        j=self.m.joint('table_free').id
        self.qa=int(self.m.jnt_qposadr[j]);self.va=int(self.m.jnt_dofadr[j])
        self.ends=np.cumsum([round(t/self.m.opt.timestep) for t in DURATIONS])-1

    def close(self):
        self.pool.close()

    def evaluate(self,waypoints,truth,scales=None,yaws=None):
        if yaws is None:yaws=np.zeros(len(waypoints))
        if scales is None:scales=np.ones(len(waypoints))
        scores=[];successes=[]
        for lo in range(0,len(waypoints),self.batch):
            wp=waypoints[lo:lo+self.batch];poses=truth[lo:lo+self.batch]
            batch_scales=scales[lo:lo+self.batch]
            _,ends=timing(batch_scales,self.m)
            control,initial_q=controls(wp,self.m,batch_scales)
            initial=np.zeros((len(wp),self.state_size))
            initial[:,1:1+self.m.nq]=self.m.qpos0
            initial[:,1+self.c.qadr]=initial_q
            initial[:,1+self.qa:1+self.qa+2]=poses[:,:2]
            angles=yaws[lo:lo+self.batch]/2
            initial[:,1+self.qa+3:1+self.qa+7]=np.column_stack([np.cos(angles),np.zeros(len(wp)),np.zeros(len(wp)),np.sin(angles)])
            states,_=self.pool.rollout(self.m,self.data,initial,control)
            final=states[np.arange(len(wp)),ends[:,-1]]
            pos=final[:,1+self.qa:1+self.qa+3]
            quat=final[:,1+self.qa+3:1+self.qa+7]
            upright=1-2*(quat[:,1]**2+quat[:,2]**2)
            speed=np.linalg.norm(final[:,1+self.m.nq+self.va:1+self.m.nq+self.va+6],axis=1)
            heights=states[np.arange(len(wp))[:,None],ends[:,[3,4]],1+self.qa+2]
            carried=(heights>.05).all(1)
            distance=np.linalg.norm(pos[:,:2]-poses[:,2:],axis=1)
            # Conservative footprint bound includes any yaw of the 3 cm table.
            inside=(np.abs(pos[:,:2]-poses[:,2:])+.0213<=.04).all(1)
            success=carried & inside & (upright>.98) & (np.abs(pos[:,2])<.003) & (speed<.01) & (distance<.02)
            finite=np.isfinite(final).all(1)
            success &= finite
            completion_seconds=(ends[:,-1]+1)*self.m.opt.timestep
            speed_bonus=3*success*(1-completion_seconds/sum(DURATIONS))
            reward=speed_bonus+10*success+carried.astype(float)+.25*np.clip(upright,0,1)-10*np.minimum(distance,1)
            scores.extend(np.where(finite,reward,-100));successes.extend(success)
        return np.array(scores),np.array(successes)


def save_model(base,residual,path):
    state=dict(base);state['mean']=base['mean']+torch.tensor(residual[:8].reshape(-1),dtype=base['mean'].dtype)
    state['genetic_refinement']=True
    state['motion_time_scale']=float(residual[8,0])
    temp=path.with_suffix('.tmp');torch.save(state,temp);temp.replace(path)


def train(args,shared,stop):
    try:
        torch.set_num_threads(1)
        predict,base=load(args.base)
        bank=np.load(args.bank)
        truth,seen=bank['truth'],bank['observed']
        if 'table_yaw' not in bank:raise ValueError('Rebuild the camera bank to include randomized table orientation')
        yaws=bank['table_yaw']
        if len(truth)<64:raise ValueError('Bank needs at least 64 independent scenes')
        predictions=np.array([predict(x) for x in seen])
        # Disjoint scene splits. The test split never participates in selection.
        split=int(.67*len(truth)); val_end=int(.84*len(truth))
        validation=np.arange(split,val_end);test=np.arange(val_end,len(truth))
        rng=np.random.default_rng(args.seed)
        population=rng.normal(0,args.sigma,(args.population,9,5));population[:,8]=0;population[:,8,0]=rng.uniform(.45,1,args.population);population[0,:8]=0;population[0,8,0]=1
        best=np.zeros((9,5));best[8,0]=1;start_generation=0
        if args.resume:
            resume=np.load(args.resume)
            population=resume['population'];best=resume['best'];start_generation=int(resume['generation'])
            rng.bit_generator.state=json.loads(str(resume['rng']))
            if population.shape==(args.population,8,5):
                population=np.pad(population,((0,0),(0,1),(0,0)))
                population[:,8,0]=rng.uniform(.45,1,args.population)
                best=np.pad(best,((0,1),(0,0)));best[8,0]=1;population[0]=best
            if population.shape!=(args.population,9,5):raise ValueError('Resume population size differs')
        with Rollout(nthread=1):
            pass
        evaluator=Evaluator(args.workers,args.rollout_batch)
        def assess(candidates,ids):
            wp=(predictions[ids][None]+candidates[:,None,:8]).reshape(-1,8,5)
            poses=np.tile(truth[ids],(len(candidates),1))
            scores,success=evaluator.evaluate(wp,poses,np.repeat(candidates[:,8,0],len(ids)),np.tile(yaws[ids],len(candidates)))
            return scores.reshape(len(candidates),-1).mean(1),success.reshape(len(candidates),-1).mean(1)
        try:
            baseline,baseline_success=assess(best[None],validation)
            shared.update(best=best.copy(),status='Training',generation=start_generation,
                          validation=float(baseline_success[0]),fitness=float(baseline[0]))
            save_model(base,best,args.output)
            log=[]
            for generation in range(start_generation,args.generations):
                if stop.is_set():break
                started=time.perf_counter()
                ids=rng.choice(split,args.scenes,replace=False)
                shared['population_snapshot'] = (generation+1, population.copy())
                fitness,success=assess(population,ids)
                elite_count=max(2,args.population//8)
                elite=population[np.argsort(fitness)[-elite_count:]]
                candidate=elite[-1]
                validation_fitness,validation_success=assess(np.array([best,candidate]),validation)
                selected=int(validation_success[1]>=validation_success[0] and validation_fitness[1]>validation_fitness[0])
                if selected:best=candidate.copy()
                save_model(base,best,args.output)
                seconds=time.perf_counter()-started
                row=dict(generation=generation+1,training_success=float(success.max()),
                         validation_success=float(validation_success[selected]),
                         validation_fitness=float(validation_fitness[selected]),seconds=seconds,
                         motion_time_scale=float(best[8,0]),completion_seconds=float(timing([best[8,0]],evaluator.m)[1][0,-1]+1)*evaluator.m.opt.timestep,
                         physics_episodes=args.population*args.scenes+2*len(validation))
                log.append(row);print(json.dumps(row),flush=True)
                shared.update(best=best.copy(),generation=generation+1,validation=row['validation_success'],
                              fitness=row['validation_fitness'],seconds=seconds,status='Training')
                parents=elite[rng.integers(elite_count,size=(2,args.population))]
                children=np.where(rng.random(population.shape)<.5,parents[0],parents[1])
                children+=rng.normal(0,args.sigma,population.shape)
                children[:,8,0]+=rng.normal(0,.06,args.population)
                population=np.clip(children,-.03,.03)
                population[:,8]=0;population[:,8,0]=np.clip(children[:,8,0],.2,1.)
                population[:elite_count]=elite;population[0]=best
                np.savez(args.state,population=population,best=best,generation=generation+1,
                         rng=json.dumps(rng.bit_generator.state))
                args.log.write_text(json.dumps(log,indent=2)+'\n')
            if not stop.is_set():
                _,test_success=assess(best[None],test)
                shared.update(status='Finished',test=float(test_success[0]))
                print(f'Held-out test success: {test_success[0]:.1%} ({len(test)} scenes)',flush=True)
                (ROOT/'reports'/'genetic_policy.evaluation.json').write_text(json.dumps(dict(test_success=float(test_success[0]),test_scenes=len(test)),indent=2)+'\n')
        finally:evaluator.close()
    except Exception as error:
        shared.update(status='Error',error=repr(error));stop.set();raise


def view(args,shared,stop):
    from mujoco import viewer
    from vision_policy import network,locate,prepare,capture,sample
    c=Controller();predict,_=load(args.base)
    state=torch.load(ROOT/'models'/'camera_model.pt',weights_only=True,map_location='cpu')
    vision=network();vision.load_state_dict(state['weights']);vision.eval()
    rng=np.random.default_rng(987654)
    page={'index':0}
    pages=(args.population+args.tiles-1)//args.tiles
    def keypress(key):
        if key in (78,110,262):page['index']=(page['index']+1)%pages
        elif key in (80,112,263):page['index']=(page['index']-1)%pages
    visual=mujoco.MjvScene(c.model,maxgeom=500)
    opt=mujoco.MjvOption();cam=mujoco.MjvCamera();perturb=mujoco.MjvPerturb()
    fields=[name for name in dir(visual.geoms[0]) if not name.startswith('_')]
    columns=int(np.ceil(np.sqrt(args.tiles)))
    rows=(args.tiles+columns-1)//columns
    offsets=[np.array([(i%columns)*.65,-(i//columns)*.60,0.]) for i in range(args.tiles)]
    with mujoco.Renderer(c.model,256,256) as renderer, viewer.launch_passive(c.model,c.data,key_callback=keypress) as window:
        # Render individual scenes into the viewer's shared geometry buffer.
        window.opt.geomgroup[:]=0;window.opt.sitegroup[:]=0
        window.cam.azimuth=90;window.cam.elevation=-65;window.cam.distance=max(columns,rows)*.85
        window.cam.lookat[:]=[.2+(columns-1)*.325,-(rows-1)*.30,.03]
        while window.is_running() and not stop.is_set():
            start,target=sample(rng);table_yaw=rng.uniform(-np.pi,np.pi);prepare(c,start,target,table_yaw)
            estimates=locate(capture(renderer,c),vision)
            snapshot=shared.get('population_snapshot')
            if snapshot is None:
                window.sync();time.sleep(.05);continue
            generation,population=snapshot
            current_page=page['index'];first=current_page*args.tiles
            candidates=population[first:first+args.tiles]
            wp=predict(np.r_[estimates[0],estimates[1]])[None]+candidates[:,:8]
            trajectory,q=controls(wp,c.model,candidates[:,8,0])
            data=[]
            for initial_q in q:
                d=mujoco.MjData(c.model);d.qpos[:]=c.data.qpos
                d.qpos[c.qadr]=initial_q;d.ctrl[:]=initial_q
                mujoco.mj_forward(c.model,d);data.append(d)
            for step in range(0,trajectory.shape[1],4):
                if not window.is_running() or stop.is_set() or page['index']!=current_page:break
                tick=time.perf_counter()
                for j,d in enumerate(data):
                    for k in range(step,min(step+4,trajectory.shape[1])):
                        d.ctrl[:]=trajectory[j,k];mujoco.mj_step(c.model,d)
                with window.lock():
                    output=window.user_scn;output.ngeom=0
                    for j,d in enumerate(data):
                        mujoco.mjv_updateScene(c.model,d,opt,perturb,cam,mujoco.mjtCatBit.mjCAT_ALL,visual)
                        for source in visual.geoms[:visual.ngeom]:
                            if source.type==int(mujoco.mjtGeom.mjGEOM_PLANE):continue
                            if output.ngeom>=output.maxgeom-2:raise RuntimeError('Viewer geometry capacity exceeded; reduce --tiles')
                            dest=output.geoms[output.ngeom]
                            for name in fields:
                                value=getattr(source,name)
                                if isinstance(value,np.ndarray):getattr(dest,name)[:]=value
                                else:setattr(dest,name,value)
                            dest.pos[:]+=offsets[j];output.ngeom+=1
                        floor=output.geoms[output.ngeom]
                        mujoco.mjv_initGeom(floor,mujoco.mjtGeom.mjGEOM_BOX,np.array([.30,.275,.002]),
                                          offsets[j]+[.19,0,-.003],np.eye(3).ravel(),np.array([.16,.20,.25,1.]))
                        output.ngeom+=1
                        label=output.geoms[output.ngeom]
                        mujoco.mjv_initGeom(label,mujoco.mjtGeom.mjGEOM_LABEL,np.zeros(3),
                                          offsets[j]+[.19,.24,.06],np.eye(3).ravel(),np.ones(4))
                        label.label=f'#{first+j+1} | {3+19*candidates[j,8,0]:.1f}s';output.ngeom+=1
                text=f"{shared.get('status','Preparing')} | Evaluating generation {shared.get('generation',0)+1}/{args.generations}\nPopulation {args.population} | showing {first+1}-{first+len(data)} | N/P: next/previous page\nValidation success {shared.get('validation',0):.0%} | Replay generation {generation}\nTable yaw {np.degrees(table_yaw):.0f} deg | same camera scene for all candidates"
                window.set_texts((int(mujoco.mjtFontScale.mjFONTSCALE_150),int(mujoco.mjtGridPos.mjGRID_TOPLEFT),text,''))
                window.sync()
                time.sleep(max(0,4*c.model.opt.timestep/args.speed-(time.perf_counter()-tick)))
    stop.set()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--tiles',type=int,default=16,help='Visible population candidates per page')
    p.add_argument('--population',type=int,default=256)
    p.add_argument('--scenes',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--rollout-batch',type=int,default=32)
    p.add_argument('--generations',type=int,default=30)
    p.add_argument('--sigma',type=float,default=.002)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--speed',type=float,default=2.,help='Viewer playback multiplier; separate from learned motion timing')
    p.add_argument('--base',type=Path,default=ROOT/'models'/'wide_motor_policy.pt')
    p.add_argument('--bank',type=Path,default=ROOT/'data'/'camera_bank_oriented.npz')
    p.add_argument('--output',type=Path,default=ROOT/'models'/'genetic_policy.pt')
    p.add_argument('--state',type=Path,default=ROOT/'data'/'genetic_state.npz')
    p.add_argument('--log',type=Path,default=ROOT/'reports'/'genetic_log.json')
    p.add_argument('--resume',type=Path)
    a=p.parse_args()
    if min(a.tiles,a.population,a.scenes,a.workers,a.rollout_batch,a.generations)<1 or a.population<8 or a.speed<=0 or a.sigma<=0:p.error('Invalid training sizes')
    shared={};stop=threading.Event()
    if a.viewer:
        worker=threading.Thread(target=train,args=(a,shared,stop),daemon=True);worker.start()
        try:view(a,shared,stop)
        finally:stop.set();worker.join()
    else:train(a,shared,stop)
    if 'error' in shared:raise RuntimeError(shared['error'])

if __name__=='__main__':main()
