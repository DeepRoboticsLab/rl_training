"""Reference eligibility labels: verified flat gait vs unsupported startup.

Static terrain labels require three wheel contacts; all verified no-fall flat
gait states are eligible, including normal swing/double-support transients.
The classifier receives only SDK57 and measured motor torques.
"""
import json
from pathlib import Path
import numpy as np
import torch
from support_estimator import ReferenceEligibilityEstimator
ROOT=Path(__file__).resolve().parent.parent;torch.set_num_threads(4);torch.manual_seed(21108);device='cuda'
out=ROOT/'runs/round108_eligibility_physical';out.mkdir(parents=True,exist_ok=True)
d=np.load(ROOT/'results/round105_contact_probe/candidate_startup_probes.npz')
raw=d['observation_and_action'][:,:,:76];bodies=d['body_names'].tolist();forces=d['body_contact_force_w']
wheels=[bodies.index(leg+'_wheel') for leg in ['fl','fr','hl','hr']]
labels=((forces[:,:,wheels,2]>5.).sum(-1)>=3).astype(np.float32)
keep=~d['post_step_failure']&(d['time'][:,None]>=2.)&(d['time'][:,None]<3.)
partition=np.broadcast_to((np.arange(raw.shape[1])%5==4)[None,:],keep.shape)
xs=[raw[keep]];ys=[labels[keep]];vs=[partition[keep]]
for i in range(6):
    data=np.load(ROOT/f'datasets/round106_support_flat/case_{i}.npz')['samples'];data=data[data[:,0]>=3.]
    x=np.zeros((len(data),76),np.float32);x[:,:57]=data[:,61:118];x[:,60:76]=data[:,118:134]/50.
    xs.append(x);ys.append(np.ones(len(x),np.float32));vs.append(np.full(len(x),i==5))
x=torch.tensor(np.concatenate(xs),device=device);y=torch.tensor(np.concatenate(ys),device=device)[:,None]
valid=torch.tensor(np.concatenate(vs),device=device);train_x=x[~valid];train_y=y[~valid];vx=x[valid];vy=y[valid]
positive=train_x[train_y[:,0]>.5];negative=train_x[train_y[:,0]<.5]
model=ReferenceEligibilityEstimator().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=1.e-3)
history=[];best=float('inf')
for step in range(2500):
    batch=torch.cat([positive[torch.randint(len(positive),(1024,),device=device)],negative[torch.randint(len(negative),(1024,),device=device)]])
    target=torch.cat([torch.ones(1024,1,device=device),torch.zeros(1024,1,device=device)])
    batch[:,:3]+=torch.randn_like(batch[:,:3])*.002;batch[:,60:76]+=torch.randn_like(batch[:,60:76])*.002
    loss=torch.nn.functional.binary_cross_entropy(model(batch),target)
    optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    if (step+1)%100==0:
        with torch.no_grad():
            pred=model(vx);safe=vy[:,0]>.5
            positive_loss=torch.nn.functional.binary_cross_entropy(pred[safe],vy[safe]);negative_loss=torch.nn.functional.binary_cross_entropy(pred[~safe],vy[~safe])
            score=float(positive_loss+negative_loss)
            row={'step':step+1,'balanced_validation_bce':score,
                'unsafe_false_allow_fraction':float((pred[~safe]>.2).float().mean()),
                'safe_fully_allowed_fraction':float((pred[safe]>=.8).float().mean())}
        history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2));print('ELIGIBILITY_STEP',row,flush=True)
        if score<best:
            best=score;torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'validation':row,
                'train_rows':len(train_x),'validation_rows':len(vx),'unsafe_train_rows':len(negative),
                'label_definition':'verified no-fall flat gait eligible; static terrain startup needs >=3 wheel contacts'},out/'best.pt')
        if (step+1)%1000==0:
            for group in optimizer.param_groups:group['lr']*=.5
print('ELIGIBILITY_DONE',best,flush=True)
