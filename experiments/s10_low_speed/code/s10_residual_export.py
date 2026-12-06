import json
from pathlib import Path
import torch
from torch import nn
from s10_policy import load_baseline
from s10_phase_torch import PhaseLateralPolicy
from s10_residual import ResidualMeanPolicy,LateralVelocityEstimate,CartesianResidualMeanPolicy


def load_residual_policy(checkpoint,phase_parameters,baseline,device='cpu'):
    p=json.loads(Path(phase_parameters).read_text())['parameters']
    residual=nn.Sequential(nn.Linear(77,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),
                           nn.Linear(128,64),nn.ELU(),nn.Linear(64,16))
    expert=PhaseLateralPolicy(load_baseline(baseline),p)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['actor_state_dict']
    if not torch.allclose(state['expert.parameters_gait'],torch.tensor(p,dtype=torch.float32),atol=1e-6,rtol=0.):
        raise ValueError('Checkpoint and phase parameters differ; phase timing must match the trained expert')
    cartesian='cartesian_scale' in state
    if cartesian:
        policy=CartesianResidualMeanPolicy(expert,residual,LateralVelocityEstimate(p),[.015,.015,.015]*4+[.15]*4)
    else:
        policy=ResidualMeanPolicy(expert,residual,LateralVelocityEstimate(p),[.25]*12+[.15]*4)
    converted={}
    for name,value in state.items():
        if name.startswith('distribution.'):
            continue
        if name.startswith('mlp.'):
            name='residual.'+name[4:]
        if name=='residual_scale':
            if cartesian:
                continue
            name='scale'
        converted[name]=value
    for name,value in policy.state_dict().items():
        if name.endswith(('smoothing_vector','lateral_crawl_offsets','yaw_crawl_offsets')) and name not in converted:
            converted[name]=value
    policy.load_state_dict(converted)
    return policy.to(device).eval()
