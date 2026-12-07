"""Bound target changes only while the commanded velocity is near zero."""
import torch
from torch import nn


class StopTransitionPolicy(nn.Module):
    def __init__(self,base,leg_step=.1,wheel_step=2.):
        super().__init__();self.base=base
        self.register_buffer('bound',torch.tensor([leg_step/.125,leg_step/.25,leg_step/.25]*4+[wheel_step/5.]*4)[None])
    def forward(self,obs):
        desired=self.base(obs);previous=obs[:,41:57]
        speed=obs[:,6:9].abs().amax(-1,keepdim=True)
        w=torch.clamp((.008-speed)/.008,0.,1.);w=w*w*(3.-2.*w)
        w=w*(previous.abs().sum(-1,keepdim=True)>1.e-6).to(obs.dtype)
        tilt=torch.linalg.vector_norm(obs[:,3:5],dim=-1,keepdim=True)
        w=w*torch.clamp((.35-tilt)/.1,0.,1.)
        limited=previous+torch.clamp(desired-previous,min=-self.bound,max=self.bound)
        return desired+w*(limited-desired)
