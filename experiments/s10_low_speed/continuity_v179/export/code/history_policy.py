"""Frozen velocity estimator plus zero-initialized native sensory columns."""
import torch
from torch import nn
from sota_policy import torque_features,combine
from factory_phase_policy import PhaseComposite
from velocity_model import VelocityEstimator


def unpack_training(full):
    return unpack_deployment(full)


def unpack_deployment(full):
    current=full[:,-76:]
    history=torch.cat([full[:,:513],current[:,:57]],-1)
    return current,history


class HistoryLow(nn.Module):
    def __init__(self,velocity_error=False,lateral_only=False):
        super().__init__();self.velocity_error=velocity_error;self.lateral_only=lateral_only;self.mlp=nn.Sequential(nn.Linear(84,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
            nn.Linear(256,128),nn.ELU(),nn.Linear(128,16))
    def forward(self,current,velocity):
        signal=velocity-current[:,6:8] if self.velocity_error else velocity
        if self.lateral_only:
            active=(current[:,7:8]>.005)&(current[:,6:7].abs()<.01)&(current[:,8:9].abs()<.01)
            signal=signal*active.to(signal.dtype)
        return self.mlp(torch.cat([torque_features(current),signal/.1],-1))


class HistoryComposite(PhaseComposite):
    def __init__(self,original,low,estimator,calibration,eligibility,protected_low=None):
        super().__init__(original,low,calibration,(.24,.30),None,eligibility)
        self.estimator=estimator
        self.protected_low=protected_low
    def forward(self,full):
        current,history=unpack_deployment(full)
        velocity=self.estimator(history).clamp(-1.,1.)
        low=self.low(current,velocity)
        if self.protected_low is not None:
            active=(current[:,7:8]>.005)&(current[:,6:7].abs()<.01)&(current[:,8:9].abs()<.01)
            low=torch.where(active,low,self.protected_low(current))
        return combine(current,low,self.original(current[:,:57]),
            self.forward_actor(current[:,:57]),self.eligibility(current))
