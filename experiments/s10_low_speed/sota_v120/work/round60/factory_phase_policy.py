"""Phase-conditioned fine-tuning of the factory network, not a residual actor.

The first 57 weight columns and all original hidden/output weights are copied
from the factory model. Nine new feature columns start at zero. External input
uses the existing 76-value SDK contract; measured-torque channels are unused.
"""
import torch
from torch import nn


def phase_features(obs, feature_dimension=66):
    assert feature_dimension==66
    phase=obs[:,57:58]*6.283185307179586
    harmonics=torch.cat([torch.sin(phase),torch.cos(phase),torch.sin(2.*phase),torch.cos(2.*phase),
        torch.sin(3.*phase),torch.cos(3.*phase),torch.sin(4.*phase),torch.cos(4.*phase)],-1)
    return torch.cat([obs[:,:57],harmonics,obs[:,59:60]],-1)


class FactoryPhaseActor(nn.Module):
    def __init__(self,feature_dimension=66):
        super().__init__()
        assert feature_dimension==66
        self.feature_dimension=feature_dimension
        self.mlp=nn.Sequential(nn.Linear(feature_dimension,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
            nn.Linear(256,128),nn.ELU(),nn.Linear(128,16))
    def forward(self,obs):return self.mlp(phase_features(obs,self.feature_dimension))


class PhaseComposite(nn.Module):
    def __init__(self,original,low,forward_calibration=None,tilt_guard=(.25,.35),support_state=None,eligibility_state=None):
        super().__init__();self.original=original;self.low=low
        self.tilt_start,self.tilt_stop=tilt_guard
        self.use_support_guard=support_state is not None
        if self.use_support_guard:
            from support_estimator import FootSupportEstimator
            self.support=FootSupportEstimator();self.support.load_state_dict(support_state)
        self.use_eligibility_guard=eligibility_state is not None
        if self.use_eligibility_guard:
            from support_estimator import ReferenceEligibilityEstimator
            self.eligibility=ReferenceEligibilityEstimator();self.eligibility.load_state_dict(eligibility_state)
        self.use_calibrated_forward=forward_calibration is not None
        if self.use_calibrated_forward:
            import copy
            from s10_policy import CalibratedPolicy
            self.forward_actor=CalibratedPolicy(copy.deepcopy(original),forward_calibration['best_commands'],forward_calibration['action_parameters'])
    def forward(self,obs):
        x_weight,w=axis_weights(obs,self.tilt_start,self.tilt_stop)
        if self.use_support_guard:
            contact_count=self.support(obs).sum(-1,keepdim=True)
            w=w*torch.clamp((contact_count-2.2)/.6,0.,1.)
        if self.use_eligibility_guard:w=w*torch.clamp((self.eligibility(obs)-.2)/.6,0.,1.)
        if not self.use_calibrated_forward:
            w=w+x_weight
            return (1.-w)*self.original(obs[:,:57])+w*self.low(obs)
        base=(1.-x_weight)*self.original(obs[:,:57])+x_weight*self.forward_actor(obs[:,:57])
        return (1.-w)*base+w*self.low(obs)


def axis_weights(obs,tilt_start=.25,tilt_stop=.35):
    c=obs[:,6:9];absolute=c.abs();speed=absolute.amax(-1,keepdim=True)
    w=torch.clamp((.20-speed)/.08,0.,1.);w=w*w*(3.-2.*w)
    start=torch.clamp(speed/.015,0.,1.);w=w*start*start*(3.-2.*start)
    others=torch.stack([absolute[:,1:3].amax(-1),torch.stack([absolute[:,0],absolute[:,2]],-1).amax(-1),absolute[:,:2].amax(-1)],-1)
    directions=torch.clamp((c-others)/.015,0.,1.)*torch.clamp((.02-others)/.01,0.,1.)
    tilt=torch.linalg.vector_norm(obs[:,3:5],dim=-1,keepdim=True)
    w=w*torch.clamp((tilt_stop-tilt)/(tilt_stop-tilt_start),0.,1.)
    return w*directions[:,0:1],w*directions[:,1:3].amax(-1,keepdim=True)*obs[:,58:59].clamp(0.,1.)


def phase_weight(obs):
    x,phase=axis_weights(obs)
    return x+phase
