"""Supervised fine-tuning of factory MLP weights; 57 inputs throughout."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from s10_policy import load_baseline
from factory_history_policy import HistoryActor
from factory_phase_policy import FactoryPhaseActor

p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch_size',type=int,default=4096)
p.add_argument('--checkpoint',default='')
p.add_argument('--history_frames',type=int,default=1);p.add_argument('--history_stride',type=int,default=1)
p.add_argument('--phase_conditioned',action='store_true')
a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(18081)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((Path(a.data)/'manifest.json').read_text())
arrays={'observation':[],'action':[],'bootstrap':[],'robot_id':[],'active':[]}
if a.phase_conditioned:arrays['clock_state']=[]
for info in manifest['files']:
    d=np.load(Path(a.data)/info['path'])
    for key in arrays:arrays[key].append(d[key] if key in d else np.ones(len(d['observation']),dtype=np.bool_))
arrays={k:np.concatenate(v) for k,v in arrays.items()}
valid=(arrays['robot_id']//5)%5==4
device='cuda'
x=torch.from_numpy(arrays['observation']).to(device);y=torch.from_numpy(arrays['action']).to(device)
if a.phase_conditioned:
    x=torch.cat([x,torch.from_numpy(arrays['clock_state']).to(device),torch.zeros(len(x),16,device=device)],-1)
weights=torch.from_numpy(np.where(arrays['bootstrap'],2.,1.).astype(np.float32)).to(device)
train_ids=torch.from_numpy(np.flatnonzero(~valid&arrays['active'])).to(device)
val_ids=torch.from_numpy(np.flatnonzero(valid&arrays['active'])).to(device)
original=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx',device)
if a.phase_conditioned:
    policy=FactoryPhaseActor().to(device);state=original.state_dict();expanded=policy.state_dict()
    for key,value in state.items():
        if key=='mlp.0.weight':expanded[key].zero_();expanded[key][:,:57]=value
        else:expanded[key].copy_(value)
    policy.load_state_dict(expanded)
elif a.history_frames>1:
    assert manifest.get('frame_order','').startswith('frame-major')
    policy=HistoryActor(57*a.history_frames).to(device)
    state=original.state_dict();expanded=policy.state_dict()
    for key,value in state.items():
        if key=='mlp.0.weight':
            expanded[key].zero_();expanded[key][:,-57:]=value
        else:expanded[key].copy_(value)
    policy.load_state_dict(expanded)
else:policy=original
policy.train()
offsets=torch.arange(a.history_frames-1,-1,-1,device=device)*a.history_stride
def features(batch):
    if a.history_frames==1:return x[batch]
    steps=batch//manifest['robots'];robots=batch%manifest['robots']
    indices=(steps[:,None]-offsets).clamp(min=0)*manifest['robots']+robots[:,None]
    return x[indices].flatten(1)
source=torch.load(ROOT/'runs/round70_factory_last2/model_59.pt',map_location='cpu',weights_only=False)
if a.checkpoint:
    state=torch.load(a.checkpoint,map_location=device,weights_only=False)['actor_state_dict']
    policy.load_state_dict({k:v for k,v in state.items() if k.startswith('mlp.')})
optimizer=torch.optim.Adam(policy.parameters(),lr=3.e-4)
dim=torch.tensor([1.]*12+[5.]*4,device=device)
history=[];best=float('inf')
(out/'data_split.json').write_text(json.dumps({'training_samples':len(train_ids),'validation_samples':len(val_ids),
    'split':'held-out robot groups, not adjacent frames','input_dimension':76 if a.phase_conditioned else 57*a.history_frames,'factory_initialization':not bool(a.checkpoint),
    'history_frames':a.history_frames,'history_stride':a.history_stride,
    'teacher_manifest':manifest},indent=2))
for epoch in range(a.epochs):
    permutation=train_ids[torch.randperm(len(train_ids),device=device)]
    policy.train();total=0.;count=0
    for batch in permutation.split(a.batch_size):
        pred=policy(features(batch));per=((pred-y[batch]).square()*dim).mean(-1)
        loss=(per*weights[batch]).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
        optimizer.step();total+=float(loss)*len(batch);count+=len(batch)
    policy.eval();validation=0.;maximum=0.
    with torch.no_grad():
        for batch in val_ids.split(a.batch_size):
            error=(policy(features(batch))-y[batch]).square()
            validation+=float((error*dim).mean(-1).sum())
            maximum=max(maximum,float(error.sqrt().max()))
    validation/=max(1,len(val_ids))
    row={'epoch':epoch+1,'training_loss':total/count,'validation_loss':validation,'validation_max_action_error':maximum}
    history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2))
    if validation<best:
        best=validation
        checkpoint={**source,'actor_state_dict':{**source['actor_state_dict'],**{k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}},
                    'iter':0,'supervised_epoch':epoch+1,'history_frames':a.history_frames,'history_stride':a.history_stride,'phase_conditioned':a.phase_conditioned}
        checkpoint['actor_state_dict']['distribution.log_std_param']=torch.full((16,),float(np.log(.025)))
        torch.save(checkpoint,out/'best.pt')
    if (epoch+1)%5==0:
        checkpoint={**source,'actor_state_dict':{**source['actor_state_dict'],**{k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}},
                    'iter':0,'supervised_epoch':epoch+1,'history_frames':a.history_frames,'history_stride':a.history_stride,'phase_conditioned':a.phase_conditioned}
        checkpoint['actor_state_dict']['distribution.log_std_param']=torch.full((16,),float(np.log(.025)))
        torch.save(checkpoint,out/f'epoch_{epoch+1}.pt')
        for group in optimizer.param_groups:group['lr']*=.7
    print('BC_EPOCH',json.dumps(row),flush=True)
print('BC_COMPLETE',best,flush=True)
