"""Factory-derived low-speed MLP with existing measured torque features."""
import torch
from torch import nn
from factory_phase_policy import phase_features,axis_weights,PhaseComposite


def torque_features(obs):
    # SDK torque is Nm/50. Nm/10 is comparable to the old joint-state scales.
    return torch.cat([phase_features(obs),obs[:,60:76]*5.],-1)


def combine(obs,low,factory,forward,eligible):
    x,_=axis_weights(obs,.25,.35)
    _,w=axis_weights(obs,.24,.30)
    w=w*torch.clamp((eligible-.2)/.6,0.,1.)
    base=(1.-x)*factory+x*forward
    return (1.-w)*base+w*low


class TorquePhaseActor(nn.Module):
    def __init__(self):
        super().__init__();self.mlp=nn.Sequential(nn.Linear(82,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
            nn.Linear(256,128),nn.ELU(),nn.Linear(128,16))
    def forward(self,obs):return self.mlp(torque_features(obs))


class SotaComposite(PhaseComposite):
    def forward(self,obs):
        return combine(obs,self.low(obs),self.original(obs[:,:57]),self.forward_actor(obs[:,:57]),self.eligibility(obs))
