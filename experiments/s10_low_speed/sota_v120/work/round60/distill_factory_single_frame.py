"""Supervised fine-tuning of factory MLP weights; 57 inputs throughout."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from s10_policy import load_baseline

p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch_size',type=int,default=4096)
p.add_argument('--checkpoint',default='');a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(18081)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((Path(a.data)/'manifest.json').read_text())
arrays={'observation':[],'action':[],'bootstrap':[],'robot_id':[]}
for info in manifest['files']:
    d=np.load(Path(a.data)/info['path'])
    for key in arrays:arrays[key].append(d[key])
arrays={k:np.concatenate(v) for k,v in arrays.items()}
valid=(arrays['robot_id']//5)%5==4
device='cuda'
x=torch.from_numpy(arrays['observation']).to(device);y=torch.from_numpy(arrays['action']).to(device)
weights=torch.from_numpy(np.where(arrays['bootstrap'],2.,1.).astype(np.float32)).to(device)
train_ids=torch.from_numpy(np.flatnonzero(~valid)).to(device)
val_ids=torch.from_numpy(np.flatnonzero(valid)).to(device)
policy=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx',device).train()
source=torch.load(ROOT/'runs/round70_factory_last2/model_59.pt',map_location='cpu',weights_only=False)
if a.checkpoint:
    state=torch.load(a.checkpoint,map_location=device,weights_only=False)['actor_state_dict']
    policy.load_state_dict({k:v for k,v in state.items() if k.startswith('mlp.')})
optimizer=torch.optim.Adam(policy.parameters(),lr=3.e-4)
dim=torch.tensor([1.]*12+[5.]*4,device=device)
history=[];best=float('inf')
(out/'data_split.json').write_text(json.dumps({'training_samples':len(train_ids),'validation_samples':len(val_ids),
    'split':'held-out robot groups, not adjacent frames','input_dimension':57,'factory_initialization':not bool(a.checkpoint),
    'teacher_manifest':manifest},indent=2))
for epoch in range(a.epochs):
    permutation=train_ids[torch.randperm(len(train_ids),device=device)]
    policy.train();total=0.;count=0
    for batch in permutation.split(a.batch_size):
        pred=policy(x[batch]);per=((pred-y[batch]).square()*dim).mean(-1)
        loss=(per*weights[batch]).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
        optimizer.step();total+=float(loss)*len(batch);count+=len(batch)
    policy.eval();validation=0.;maximum=0.
    with torch.no_grad():
        for batch in val_ids.split(a.batch_size):
            error=(policy(x[batch])-y[batch]).square()
            validation+=float((error*dim).mean(-1).sum())
            maximum=max(maximum,float(error.sqrt().max()))
    validation/=max(1,len(val_ids))
    row={'epoch':epoch+1,'training_loss':total/count,'validation_loss':validation,'validation_max_action_error':maximum}
    history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2))
    if validation<best:
        best=validation
        checkpoint={**source,'actor_state_dict':{**source['actor_state_dict'],**{k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}},
                    'iter':0,'supervised_epoch':epoch+1}
        checkpoint['actor_state_dict']['distribution.log_std_param']=torch.full((16,),float(np.log(.025)))
        torch.save(checkpoint,out/'best.pt')
    if (epoch+1)%5==0:
        checkpoint={**source,'actor_state_dict':{**source['actor_state_dict'],**{k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}},
                    'iter':0,'supervised_epoch':epoch+1}
        checkpoint['actor_state_dict']['distribution.log_std_param']=torch.full((16,),float(np.log(.025)))
        torch.save(checkpoint,out/f'epoch_{epoch+1}.pt')
        for group in optimizer.param_groups:group['lr']*=.7
    print('BC_EPOCH',json.dumps(row),flush=True)
print('BC_COMPLETE',best,flush=True)
