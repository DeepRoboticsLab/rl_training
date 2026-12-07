"""Bounded feedback residual; no ground-truth velocity/terrain actor input."""
import torch
from torch import nn
from rsl_rl.models import MLPModel


class SmoothResidualPolicy(nn.Module):
    def __init__(self,teacher,mlp,scale):
        super().__init__();self.teacher=teacher;self.mlp=mlp
        self.register_buffer('scale',scale.clone())

    def forward(self,raw):
        # Continuous phase features avoid a learned discontinuity at wraparound.
        phase=raw[:,57:58]*6.283185307179586
        features=torch.cat([raw[:,:57],torch.sin(phase),torch.cos(phase),raw[:,58:]],-1)
        residual=torch.tanh(self.mlp(features))*self.scale
        command=raw[:,6:9]
        active=torch.clamp((command[:,1:2]-.005)/.02,0.,1.)
        active*=torch.clamp((.15-command[:,1:2])/.09,0.,1.)
        active*=torch.clamp((.01-command[:,0:1].abs())/.005,0.,1.)
        active*=torch.clamp((.01-command[:,2:3].abs())/.005,0.,1.)
        active*=raw[:,58:59]
        return self.teacher(raw)+active*residual


class SmoothResidualActor(MLPModel):
    def __init__(self,*args,teacher,**kwargs):
        super().__init__(*args,**kwargs)
        self.teacher=torch.jit.load(teacher,map_location='cpu').eval()
        for p in self.teacher.parameters():p.requires_grad_(False)
        self.register_buffer('scale',torch.tensor([.45]*12+[.12]*4))
        last=[m for m in self.mlp.modules() if isinstance(m,nn.Linear)][-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)

    def _get_latent_dim(self):return self.obs_dim+1

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=MLPModel.get_latent(self,obs,masks,hidden_state)
        phase=raw[:,57:58]*6.283185307179586
        features=torch.cat([raw[:,:57],torch.sin(phase),torch.cos(phase),raw[:,58:]],-1)
        command=raw[:,6:9]
        active=torch.clamp((command[:,1:2]-.005)/.02,0.,1.)
        active*=torch.clamp((.15-command[:,1:2])/.09,0.,1.)
        active*=torch.clamp((.01-command[:,0:1].abs())/.005,0.,1.)
        active*=torch.clamp((.01-command[:,2:3].abs())/.005,0.,1.)
        active*=raw[:,58:59]
        output=self.teacher(raw)+active*torch.tanh(self.mlp(features))*self.scale
        if stochastic_output:
            self.distribution.update(output);return self.distribution.sample()
        return output

    def raw_policy(self):return SmoothResidualPolicy(self.teacher,self.mlp,self.scale)
