"""Fine-tune factory MLP as a phase-conditioned reference controller.

Counterfactual phase/heading/previous-action perturbations prevent the student
from merely echoing the previous action. Startup/recovery blending is external
and exactly preserves the factory controller at blend=0.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from s10_policy import load_baseline
from factory_phase_policy import FactoryPhaseActor
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=6000)
p.add_argument('--checkpoint',default='');a=p.parse_args()
torch.set_num_threads(4);torch.manual_seed(18087);device='cuda'
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
datasets=[]
for folder in ['round82_raw_history','round84_mujoco_history']:
    directory=ROOT/'datasets'/folder;manifest=json.loads((directory/'manifest.json').read_text())
    samples=[];validation=[]
    for info in manifest['files']:
        d=np.load(directory/info['path']);keep=d['active']
        samples.append(d['observation'][keep]);validation.append(((d['robot_id'][keep]//5)%5)==4)
    x=np.concatenate(samples);v=np.concatenate(validation)
    datasets.append((torch.from_numpy(x[~v]).to(device),torch.from_numpy(x[v]).to(device)))
teacher=torch.jit.load(str(ROOT/'artifacts/phase_v59_full/policy_jit.pt'),map_location=device).eval()
for parameter in teacher.parameters():parameter.requires_grad_(False)
original=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx',device)
policy=FactoryPhaseActor().to(device)
state=policy.state_dict()
for key,value in original.state_dict().items():
    if key=='mlp.0.weight':state[key].zero_();state[key][:,:57]=value
    else:state[key].copy_(value)
policy.load_state_dict(state)
if a.checkpoint:
    previous=torch.load(a.checkpoint,map_location=device,weights_only=False)['actor_state_dict']
    policy.load_state_dict({k:v for k,v in previous.items() if k.startswith('mlp.')})
initial_error=0.
if not a.checkpoint:
    with torch.no_grad():
        example=torch.zeros(64,76,device=device);example[:,5]=-1.;example[:,57:60]=torch.rand(64,3,device=device)
        initial_error=float((policy(example)-original(example[:,:57])).abs().max())
(out/'factory_initialization.json').write_text(json.dumps({'source':'factory ONNX','existing_weight_columns':'first57 copied exactly; all hidden/output weights copied',
    'new_feature_weights':'nine Fourier/heading columns initialized to zero','initial_output_max_error':initial_error,
    'external_input_dimension':76,'internal_feature_dimension':66,'measured_torques_used':False},indent=2))


def probes(batch,validation=False):
    rows=[]
    for tr,va in datasets:
        source=va if validation else tr
        rows.append(source[torch.randint(len(source),(batch//2,),device=device)])
    raw=torch.cat(rows)
    full=torch.zeros(batch,76,device=device);full[:,:57]=raw
    full[:,57]=torch.rand(batch,device=device);full[:,58]=1.
    full[:,59]=(torch.randn(batch,device=device)*.15).clamp(-.5,.5)
    # Teach the true contraction around the phase reference, not action copying.
    full[:,41:57]+=torch.randn(batch,16,device=device)*.08
    full[:,:3]+=torch.randn(batch,3,device=device)*.005
    with torch.no_grad():target=teacher(full)
    return full,target


validation_x,validation_y=probes(40000,True)
optimizer=torch.optim.Adam(policy.parameters(),lr=5.e-4)
weights=torch.tensor([1.]*12+[5.]*4,device=device)
history=[];source=torch.load(ROOT/'runs/round70_factory_last2/model_59.pt',map_location='cpu',weights_only=False);best=float('inf')
for step in range(a.steps):
    policy.train();x,y=probes(4096)
    loss=((policy(x)-y).square()*weights).mean()
    optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.);optimizer.step()
    if (step+1)%100==0:
        policy.eval()
        with torch.no_grad():
            errors=torch.cat([(policy(xx)-yy) for xx,yy in zip(validation_x.split(4096),validation_y.split(4096))])
            validation=float((errors.square()*weights).mean());maximum=float(errors.abs().max())
        row={'step':step+1,'training_loss':float(loss),'validation_loss':validation,'validation_max_error':maximum}
        history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2));print('REFERENCE_STEP',row,flush=True)
        if validation<best:
            best=validation
            checkpoint={**source,'actor_state_dict':{**source['actor_state_dict'],**{k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}},
                        'iter':0,'phase_conditioned':True,'phase_reference':True,'supervised_step':step+1}
            checkpoint['actor_state_dict']['distribution.log_std_param']=torch.full((16,),float(np.log(.015)))
            torch.save(checkpoint,out/'best.pt')
        if (step+1)%1000==0:
            checkpoint={**source,'actor_state_dict':{**source['actor_state_dict'],**{k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}},
                        'iter':0,'phase_conditioned':True,'phase_reference':True,'supervised_step':step+1}
            checkpoint['actor_state_dict']['distribution.log_std_param']=torch.full((16,),float(np.log(.015)))
            torch.save(checkpoint,out/f'step_{step+1}.pt')
            for group in optimizer.param_groups:group['lr']*=.7
print('REFERENCE_DONE',best,flush=True)
