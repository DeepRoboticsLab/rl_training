"""Autoregressive target-rate control around the factory-finetuned actor.

All state is already supplied by SDK76. Ordinary-speed mapping is retained.
Low-speed stop/negative handoffs are intentionally rate-limited; steady factory
targets inside the bound are unchanged. Large tilt/gyro restores full response.
"""
import torch
from torch import nn


class TargetRatePolicy(nn.Module):
    def __init__(self,base,leg_step=.06,wheel_step=.8,tilt_start=.2,tilt_stop=.3,gyro_stop=2.):
        super().__init__();self.base=base
        self.register_buffer('step_bound',torch.tensor([leg_step/.125,leg_step/.25,leg_step/.25]*4+[wheel_step/5.]*4))
        self.tilt_start=tilt_start;self.tilt_stop=tilt_stop;self.gyro_stop=gyro_stop
    def forward(self,obs):
        desired=self.base(obs);previous=obs[:,41:57]
        difference=desired-previous
        limited=previous+torch.maximum(torch.minimum(difference,self.step_bound),-self.step_bound)
        speed=obs[:,6:9].abs().amax(-1,keepdim=True)
        weight=torch.clamp((.20-speed)/.08,0.,1.);weight=weight*weight*(3.-2.*weight)
        started=(previous.abs().sum(-1,keepdim=True)>1.e-6).to(weight.dtype)
        tilt=torch.linalg.vector_norm(obs[:,3:5],dim=-1,keepdim=True)
        gyro=torch.linalg.vector_norm(obs[:,:2]*4.,dim=-1,keepdim=True)
        weight=weight*started*torch.clamp((self.tilt_stop-tilt)/(self.tilt_stop-self.tilt_start),0.,1.)
        weight=weight*torch.clamp((self.gyro_stop-gyro)/.75,0.,1.)
        return desired+weight*(limited-desired)
