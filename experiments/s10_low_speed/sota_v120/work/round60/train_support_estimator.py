"""Supervised contact labels are privileged; predictor inputs are SDK76 only."""
import json
from pathlib import Path
import numpy as np
import torch
from support_estimator import FootSupportEstimator
ROOT=Path(__file__).resolve().parent.parent;torch.set_num_threads(4);torch.manual_seed(21106);device='cuda'
out=ROOT/'runs/round106_support';out.mkdir(parents=True,exist_ok=True)
d=np.load(ROOT/'results/round105_contact_probe/candidate_startup_probes.npz')
raw=d['observation_and_action'][:,:,:76];bodies=d['body_names'].tolist();forces=d['body_contact_force_w']
wheels=[bodies.index(leg+'_wheel') for leg in ['fl','fr','hl','hr']]
labels=(forces[:,:,wheels,2]>5.).astype(np.float32);keep=~d['post_step_failure']
partition=np.broadcast_to((np.arange(raw.shape[1])%5==4)[None,:],keep.shape)
xs=[raw[keep]];ys=[labels[keep]];vs=[partition[keep]]
for i in range(6):
    data=np.load(ROOT/f'datasets/round106_support_flat/case_{i}.npz')['samples']
    x=np.zeros((len(data),76),np.float32);x[:,:57]=data[:,61:118];x[:,60:76]=data[:,118:134]/50.
    xs.append(x);ys.append((data[:,7:11]>5.).astype(np.float32));vs.append(np.full(len(data),i==5))
x=torch.tensor(np.concatenate(xs),device=device);y=torch.tensor(np.concatenate(ys),device=device)
valid=torch.tensor(np.concatenate(vs),device=device);train_x=x[~valid];train_y=y[~valid];valid_x=x[valid];valid_y=y[valid]
model=FootSupportEstimator().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=1.e-3)
best=float('inf');history=[]
for step in range(3000):
    ids=torch.randint(len(train_x),(2048,),device=device);batch=train_x[ids].clone()
    batch[:,:3]+=torch.randn_like(batch[:,:3])*.002;batch[:,60:76]+=torch.randn_like(batch[:,60:76])*.002
    predicted=model(batch);target=train_y[ids]
    loss=torch.nn.functional.binary_cross_entropy(predicted,target)+.3*(predicted.sum(-1)-target.sum(-1)).square().mean()
    optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    if (step+1)%100==0:
        with torch.no_grad():
            pred=model(valid_x);vl=float(torch.nn.functional.binary_cross_entropy(pred,valid_y))
            safe=valid_y.sum(-1)>=3;estimated=pred.sum(-1)>=2.7
            row={'step':step+1,'validation_bce':vl,'contact_accuracy':float(((pred>=.5)==valid_y.bool()).float().mean()),
                'unsafe_false_allow_fraction':float(estimated[~safe].float().mean()),'safe_allowed_fraction':float(estimated[safe].float().mean())}
        history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2));print('SUPPORT_STEP',row,flush=True)
        if vl<best:
            best=vl;torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'validation':row,'train_rows':len(train_x),'validation_rows':len(valid_x)},out/'best.pt')
        if (step+1)%1000==0:
            for group in optimizer.param_groups:group['lr']*=.5
print('SUPPORT_DONE',best,flush=True)
