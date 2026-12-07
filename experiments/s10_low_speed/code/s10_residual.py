"""Contact-aware bounded residual around a periodic lateral gait.

All actor inputs are available in S10 SDK: the original 57 values, three phase/
heading states and 16 measured joint torques (scaled by 1/50).
"""
import json
from pathlib import Path
import torch
from torch import nn
from rsl_rl.models import MLPModel
from s10_policy import load_baseline
from s10_phase_torch import PhaseLateralPolicy


class LateralVelocityEstimate(nn.Module):
    def __init__(self,parameters):
        super().__init__()
        self.register_buffer('default',torch.tensor([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65]))
        self.register_buffer('side',torch.tensor([1.,-1.,1.,-1.]))
        self.register_buffer('fore',torch.tensor([1.,1.,-1.,-1.]))
        self.register_buffer('offsets',torch.tensor([0.,.5,.5+.25*parameters[15],.25*parameters[15]]))
        self.duty=float(parameters[4])

    def forward(self,obs):
        q=(obs[:,9:21]+self.default).reshape(-1,4,3)
        dq=(obs[:,25:37]*20.).reshape(-1,4,3)
        hip,hy,knee=q[:,:,0],q[:,:,1],q[:,:,2]
        planar_x=.18*(torch.sin(hy)+torch.sin(hy+knee))
        planar_z=-.18*(torch.cos(hy)+torch.cos(hy+knee))
        lateral=self.side*(.0779+.045891)
        foot_y=lateral*torch.cos(hip)+planar_z*torch.sin(hip)+self.side*.0574
        foot_z=-lateral*torch.sin(hip)+planar_z*torch.cos(hip)
        foot_x=planar_x+self.fore*.2277
        derivative_y=foot_z*dq[:,:,0]+planar_x*torch.sin(hip)*dq[:,:,1]
        derivative_y+=.18*torch.sin(hy+knee)*torch.sin(hip)*dq[:,:,2]
        gyro=obs[:,:3]*4.
        velocity=-derivative_y-gyro[:,2:3]*foot_x+gyro[:,0:1]*foot_z
        gravity=obs[:,3:6]
        gravity=gravity/torch.clamp(torch.linalg.vector_norm(gravity,dim=-1,keepdim=True),min=.5)
        vertical=-(gravity[:,0:1]*foot_x+gravity[:,1:2]*foot_y+gravity[:,2:3]*foot_z)
        axle_up=gravity[:,1:2]*torch.cos(hip)-gravity[:,2:3]*torch.sin(hip)
        radius=.081*torch.sqrt(torch.clamp(1.-axle_up.square(),min=.01))+.0185*axle_up.abs()
        bottom=vertical-radius
        distance=bottom-bottom.amin(-1,keepdim=True)
        height_weight=torch.exp(-torch.clamp(distance,0.,.05)/.006)
        planned=torch.remainder(obs[:,57:58]+self.offsets,1.)<self.duty
        load=torch.abs(obs[:,62:72:3]*50.)
        load=torch.clamp(load/3.,.1,2.)
        weights=height_weight*(.25+.75*planned.float())*(.5+load)
        estimate=torch.sum(weights*velocity,-1,keepdim=True)/torch.clamp(weights.sum(-1,keepdim=True),min=.01)
        return torch.clamp(estimate,-.5,.5)


class ResidualMeanPolicy(nn.Module):
    def __init__(self,expert,residual,estimator,scale):
        super().__init__()
        self.expert=expert
        self.residual=residual
        self.estimator=estimator
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))

    def forward(self,obs):
        features=torch.cat([obs,self.estimator(obs)],dim=-1)
        correction=torch.tanh(self.residual(features))*self.scale
        active=torch.clamp(obs[:,7:8]/.015,0.,1.)*obs[:,58:59]
        active*=torch.clamp((.02-obs[:,6:7].abs())/.01,0.,1.)
        active*=torch.clamp((.02-obs[:,8:9].abs())/.01,0.,1.)
        active*=torch.clamp((.15-obs[:,6:9].abs().amax(-1,keepdim=True))/.09,0.,1.)
        return self.expert(obs[:,:60])+active*correction*self.expert.smoothing_vector


class PhaseResidualActor(MLPModel):
    def __init__(self,*args,phase_parameters,baseline_path,residual_scale=.25,**kwargs):
        super().__init__(*args,**kwargs)
        parameters=json.loads(Path(phase_parameters).read_text())['parameters']
        self.expert=PhaseLateralPolicy(load_baseline(baseline_path),parameters)
        for parameter in self.expert.parameters():
            parameter.requires_grad_(False)
        self.estimator=LateralVelocityEstimate(parameters)
        self.register_buffer('residual_scale',torch.tensor([residual_scale]*12+[.15]*4))
        linear=[module for module in self.mlp.modules() if isinstance(module,nn.Linear)][-1]
        nn.init.zeros_(linear.weight)
        nn.init.zeros_(linear.bias)

    def _get_latent_dim(self):
        return self.obs_dim+1

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=super().get_latent(obs,masks,hidden_state)
        features=torch.cat([raw,self.estimator(raw)],-1)
        correction=torch.tanh(self.mlp(features))*self.residual_scale
        active=torch.clamp(raw[:,7:8]/.015,0.,1.)*raw[:,58:59]
        active*=torch.clamp((.02-raw[:,6:7].abs())/.01,0.,1.)
        active*=torch.clamp((.02-raw[:,8:9].abs())/.01,0.,1.)
        active*=torch.clamp((.15-raw[:,6:9].abs().amax(-1,keepdim=True))/.09,0.,1.)
        output=self.expert(raw[:,:60])+active*correction*self.expert.smoothing_vector
        if stochastic_output:
            self.distribution.update(output)
            return self.distribution.sample()
        return output

    def raw_policy(self):
        return ResidualMeanPolicy(self.expert,self.mlp,self.estimator,self.residual_scale)


class CartesianResidualMeanPolicy(nn.Module):
    def __init__(self,expert,residual,estimator,scale):
        super().__init__()
        self.expert=expert
        self.residual=residual
        self.estimator=estimator
        self.register_buffer('cartesian_scale',torch.as_tensor(scale,dtype=torch.float32))

    def forward(self,obs):
        features=torch.cat([obs,self.estimator(obs)],dim=-1)
        correction=torch.tanh(self.residual(features))*self.cartesian_scale
        return self.expert.with_foot_correction(obs[:,:60],correction)


class CartesianPhaseResidualActor(PhaseResidualActor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.register_buffer('cartesian_scale',torch.tensor([.015,.015,.015]*4+[.15]*4))

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=MLPModel.get_latent(self,obs,masks,hidden_state)
        features=torch.cat([raw,self.estimator(raw)],-1)
        correction=torch.tanh(self.mlp(features))*self.cartesian_scale
        output=self.expert.with_foot_correction(raw[:,:60],correction)
        if stochastic_output:
            self.distribution.update(output)
            return self.distribution.sample()
        return output

    def raw_policy(self):
        return CartesianResidualMeanPolicy(self.expert,self.mlp,self.estimator,self.cartesian_scale)
