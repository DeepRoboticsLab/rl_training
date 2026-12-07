"""Progressive command conditioning with an inherited moving native gait."""
import torch
from torch import nn
from stateful_policy import StatefulPolicy
from continuous_policy import SmoothLow,smooth
from sota_policy import torque_features


def canonical_current(current):
    c=current[:,6:9];u=((c[:,1:3]-.05)/.005).clamp(0.,1.)
    capped=c[:,1:3].clamp(max=.05)+.005*(u-u.pow(3)+.5*u.pow(4))
    mapped=torch.cat([c[:,0:1],capped],-1)
    return torch.cat([current[:,:6],mapped,current[:,9:]],-1),c-mapped


class GoalLow89(SmoothLow):
    def __init__(self):super().__init__(True,True);self.mlp[0]=nn.Linear(89,512)
    def forward(self,current,velocity):
        canonical,delta=canonical_current(current);c=canonical[:,6:9];actual=current[:,6:9]
        lateral=smooth(c[:,1:2]/.015)*smooth((.02-torch.maximum(c[:,0:1].abs(),c[:,2:3].abs()))/.01)
        yaw=smooth(actual[:,2:3]/.015)*smooth((.02-torch.maximum(actual[:,0:1].abs(),actual[:,1:2].abs()))/.01)
        features=torch.cat([torque_features(canonical),(velocity-c[:,:2])*lateral/.1,delta/.1,(velocity-actual[:,:2])*yaw/.1],-1)
        return self.mlp(features)


class GoalPolicy(StatefulPolicy):
    def __init__(self,parent,new_low):super().__init__(parent);self.new_low=new_low
    def forward(self,full):
        current=full[:,-76:];history=torch.cat([full[:,:513],current[:,:57]],-1);c=current[:,6:9]
        tilt=current[:,3:5].norm(dim=-1,keepdim=True);base=self.forward_action(current[:,:57],c,c,tilt)
        velocity=self.estimator(history).clamp(-1.,1.);canonical,_=canonical_current(current)
        old=self.low(canonical,velocity);new=self.new_low(current,velocity)
        positive=c[:,1:3].clamp(min=0.).amax(-1,keepdim=True);extension=smooth((positive-.05)/.01)
        low=(1.-extension)*old+extension*new
        domain=smooth((.5-positive)/.2)*smooth((.06-c[:,0:1].abs())/.03)*smooth((.02-torch.clamp(-c[:,1:3],min=0.).amax(-1,keepdim=True))/.01)
        w=smooth(positive/.015)*domain*current[:,58:59].clamp(0.,1.)*((self.eligibility(current)-.2)/.6).clamp(0.,1.)*((.30-tilt)/.06).clamp(0.,1.)
        return (1.-w)*base+w*low
