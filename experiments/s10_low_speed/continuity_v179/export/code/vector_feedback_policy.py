"""Function-preserving normalized goal channels for the existing spatial gait."""
import torch
from torch import nn
from command_policy import GoalPolicy,GoalLow89,canonical_current
from continuous_policy import smooth
from sota_policy import torque_features
def cap(value,begin,end):
    u=((value-begin)/(end-begin)).clamp(0.,1.)
    return value-.5*(end-begin)*u.square()-(value-end).clamp(min=0.)
def direction_preserving_current(current):
    actual=current[:,6:9];pair=actual[:,1:3]
    magnitude=pair.square().sum(-1,keepdim=True).clamp(min=1.e-12).sqrt()
    u=((magnitude-.05)/.005).clamp(0.,1.)
    bounded=magnitude.clamp(max=.05)+.005*(u-u.pow(3)+.5*u.pow(4))
    mapped=pair*(bounded/magnitude)
    mapped=torch.where(magnitude<=.05,pair,mapped)
    # Exact single-axis arithmetic preserves every frozen pure-command regression.
    original,_=canonical_current(current)
    mapped_y=torch.where(pair[:,1:2]==0.,original[:,7:8],mapped[:,0:1])
    mapped_z=torch.where(pair[:,0:1]==0.,original[:,8:9],mapped[:,1:2])
    command=torch.cat([actual[:,0:1],mapped_y,mapped_z],-1)
    return torch.cat([current[:,:6],command,current[:,9:]],-1),actual-command

class NormalizedGoalLow91(GoalLow89):
    def __init__(self):super().__init__();self.mlp[0]=nn.Linear(91,512)
    def forward(self,current,velocity):
        canonical,delta=direction_preserving_current(current);c=canonical[:,6:9];actual=current[:,6:9]
        y_domain=smooth((.02-actual[:,2:3].abs())/.01)*smooth((.06-actual[:,0:1].abs())/.03)
        z_domain=smooth((.02-torch.maximum(actual[:,0:1].abs(),actual[:,1:2].abs()))/.01)
        y=cap(actual[:,1:2],.14,.16)
        z=cap(actual[:,2:3],.19,.21)
        spatial=torch.cat([actual[:,0:1],y,z],-1)
        lateral=smooth(c[:,1:2]/.015)*smooth((.02-torch.maximum(c[:,0:1].abs(),c[:,2:3].abs()))/.01)
        yaw=smooth(actual[:,2:3]/.015)*smooth((.02-torch.maximum(c[:,0:1].abs(),c[:,1:2].abs()))/.01)
        features=torch.cat([torque_features(canonical),(velocity-c[:,:2])*lateral/.1,(spatial-c)/.1,(velocity-actual[:,:2])*yaw/.1,actual[:,1:3]/.3],-1)
        return self.mlp(features)
