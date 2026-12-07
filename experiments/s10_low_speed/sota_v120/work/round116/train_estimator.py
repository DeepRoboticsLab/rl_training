"""Controlled1/10-frame estimator ablation across two engines.

Whole Isaac robot groups and whole MuJoCo physics episodes are split before
sampling. Test data are evaluated only after validation-based checkpointing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort
import torch
from velocity_model import VelocityEstimator
ROOT=Path(__file__).resolve().parent.parent


class Pool:
    def __init__(self,observation,velocity,splits,stride,device):
        self.observation=torch.from_numpy(observation).to(device)
        self.velocity=torch.from_numpy(velocity).to(device)
        self.indices={key:torch.from_numpy(np.flatnonzero(value)).long().to(device) for key,value in splits.items()}
        self.stride=stride
    def sample(self,split,count,history,generator):
        pool=self.indices[split]
        indices=pool[torch.randint(len(pool),(count,),device=pool.device,generator=generator)]
        return self.at(indices,history)
    def at(self,indices,history):
        offsets=torch.arange(history-1,-1,-1,device=indices.device)*self.stride
        return self.observation[indices[:,None]-offsets[None,:]].flatten(1),self.velocity[indices]


def load_pools(device):
    directory=ROOT/'datasets/round82_raw_history';manifest=json.loads((directory/'manifest.json').read_text())
    chunks=[];targets=[];active=[];robots=[]
    for info in manifest['files']:
        data=np.load(directory/info['path']);chunks.append(data['observation']);targets.append(data['velocity'][:,:2])
        active.append(data['active']);robots.append(data['robot_id'])
    observation=np.concatenate(chunks);velocity=np.concatenate(targets);valid=np.concatenate(active)
    group=(np.concatenate(robots)//5)%5;n=int(manifest['robots'])
    valid[:9*n]=False
    isaac=Pool(observation,velocity,{'train':valid&(group<3),'validation':valid&(group==3),'test':valid&(group==4)},n,device)
    directory=ROOT/'datasets/round116_velocity_mujoco';manifest=json.loads((directory/'manifest.json').read_text())
    assert len(manifest['files'])==90,'Complete all90 episodes before training'
    chunks=[];targets=[];split_arrays={'train':[],'validation':[],'test':[]}
    for info in manifest['files']:
        data=np.load(directory/info['path']);valid=data['valid'].copy();valid[:9]=False
        chunks.append(data['observation']);targets.append(data['velocity'])
        episode=int(Path(info['path']).stem.split('_')[-1]);repetition=episode%6
        split='train' if repetition<4 else ('validation' if repetition==4 else 'test')
        for key in split_arrays:split_arrays[key].append(valid if split==key else np.zeros(len(valid),dtype=np.bool_))
    mujoco=Pool(np.concatenate(chunks),np.concatenate(targets),{key:np.concatenate(v) for key,v in split_arrays.items()},1,device)
    return {'isaac':isaac,'mujoco':mujoco}


@torch.no_grad()
def evaluate(model,pools,split):
    result={}
    for engine,pool in pools.items():
        prediction=[];target=[];commands=[]
        for indices in pool.indices[split].split(8192):
            x,y=pool.at(indices,model.history);prediction.append(model(x).cpu().numpy());target.append(y.cpu().numpy())
            commands.append(pool.observation[indices,6:9].cpu().numpy())
        prediction=np.concatenate(prediction);target=np.concatenate(target);command=np.concatenate(commands)
        error=prediction-target
        group={'n':len(error),'rmse_xy':np.sqrt(np.mean(error**2,0)).tolist(),'bias_xy':error.mean(0).tolist(),
            'mae_xy':np.abs(error).mean(0).tolist(),'command_prior_rmse_xy':np.sqrt(np.mean((command[:,:2]-target)**2,0)).tolist()}
        for axis,index in [('x',0),('y',1),('yaw',2)]:
            valid=(command[:,index]>.01)&(command.max(-1)<.1)
            if valid.any():
                group[axis+'_005']={'n':int(valid.sum()),'rmse_xy':np.sqrt(np.mean(error[valid]**2,0)).tolist(),
                    'bias_xy':error[valid].mean(0).tolist(),'mae_xy':np.abs(error[valid]).mean(0).tolist()}
        result[engine]=group
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=4000);a=p.parse_args()
    torch.set_num_threads(4);device='cuda';pools=load_pools(device)
    means=[];seconds=[]
    for pool in pools.values():
        data=pool.observation[pool.indices['train']];means.append(data.mean(0));seconds.append(data.square().mean(0))
    mean=torch.stack(means).mean(0);std=(torch.stack(seconds).mean(0)-mean.square()).clamp(min=.0025).sqrt()
    all_results={}
    for history in [1,10]:
        torch.manual_seed(264116);model=VelocityEstimator(history,mean.cpu(),std.cpu()).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=3.e-4)
        generator=torch.Generator(device=device);generator.manual_seed(264117)
        out=ROOT/'runs'/('round116_velocity_h'+str(history));out.mkdir(parents=True,exist_ok=True)
        best=float('inf');losses=[]
        for step in range(a.updates):
            batch=[pool.sample('train',2048,history,generator) for pool in pools.values()]
            x=torch.cat([item[0] for item in batch]);target=torch.cat([item[1] for item in batch])
            prediction=model(x);loss=((prediction-target)/.1).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            if step%100==0:
                losses.append({'step':step,'loss':float(loss)});print('VELOCITY_FIT',history,step,float(loss),flush=True)
            if (step+1)%500==0 or step+1==a.updates:
                validation=evaluate(model,pools,'validation')
                score=float(np.mean([v['y_005']['rmse_xy'][1] for v in validation.values()]))
                print('VELOCITY_VALIDATION',history,step+1,json.dumps(validation),flush=True)
                if score<best:
                    best=score;torch.save({'state_dict':model.state_dict(),'history':history,'step':step+1,
                        'validation':validation,'commands_masked':True,'privileged_inputs':[]},out/'best.pt')
        checkpoint=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(checkpoint['state_dict'])
        test=evaluate(model,pools,'test');validation=checkpoint['validation']
        model=model.cpu().eval();sample=torch.zeros(1,57*history)
        torch.onnx.export(model,sample,str(out/'estimator.onnx'),input_names=['history'],output_names=['velocity_xy'],
            opset_version=17,dynamo=False)
        graph=onnx.load(str(out/'estimator.onnx'));onnx.helper.set_model_props(graph,{
            'purpose':'Measured-state velocity estimation; no action output','history_frames':str(history),
            'base_observation_dimension':'57','commands_masked':'1','privileged_inputs':'none',
            'velocity_units':'m/s body frame','publication_hold':'1'})
        onnx.checker.check_model(graph);onnx.save(graph,str(out/'estimator.onnx'))
        options=ort.SessionOptions();options.intra_op_num_threads=1
        session=ort.InferenceSession(str(out/'estimator.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        rng=np.random.default_rng(264116);error=0.;command_error=0.
        for _ in range(50):
            x=rng.normal(0,.15,(1,57*history)).astype(np.float32)
            with torch.no_grad():expected=model(torch.from_numpy(x)).numpy()
            error=max(error,float(np.abs(expected-session.run(None,{'history':x})[0]).max()))
            changed=x.reshape(1,history,57).copy();changed[:,:,6:9]+=rng.normal(0,1,(1,history,3));changed=changed.reshape(1,-1)
            with torch.no_grad():command_error=max(command_error,float(np.abs(expected-model(torch.from_numpy(changed)).numpy()).max()))
        assert error<2.e-5 and command_error==0.,(error,command_error)
        receipt={'history':history,'selected_update':checkpoint['step'],'validation':validation,'independent_test':test,
            'onnx_torch_max_error':error,'command_mask_invariance_error':command_error,'deployment_connected':False,
            'sha256':hashlib.sha256((out/'estimator.onnx').read_bytes()).hexdigest(),
            'split':'Whole robot groups/whole physics episodes; train0:3/0:4, validation3/4, test4/5',
            'inputs':'IMU, joint positions/velocities, previous actions only; commands masked; no phase, time, true velocity, terrain or contact labels in inputs'}
        (out/'results.json').write_text(json.dumps(receipt,indent=2));(out/'losses.json').write_text(json.dumps(losses,indent=2))
        all_results[str(history)]=receipt;print('VELOCITY_TEST',history,json.dumps(receipt),flush=True)
    (ROOT/'round116/estimator_ablation.json').write_text(json.dumps(all_results,indent=2))


if __name__=='__main__':main()
