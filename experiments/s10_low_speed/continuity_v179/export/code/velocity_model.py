"""History velocity estimator. Commands and all simulator-only channels excluded."""
import torch
from torch import nn


class VelocityEstimator(nn.Module):
    def __init__(self,history=10,mean=None,std=None):
        super().__init__();self.history=history
        self.register_buffer('mean',torch.zeros(57) if mean is None else mean)
        self.register_buffer('std',torch.ones(57) if std is None else std)
        mask=torch.ones(57);mask[6:9]=0.;self.register_buffer('mask',mask)
        self.mlp=nn.Sequential(nn.Linear(history*57,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,2))
    def forward(self,history):
        frames=history.reshape(-1,self.history,57)
        features=(((frames-self.mean)/self.std).clamp(-10.,10.)*self.mask).flatten(1)
        return self.mlp(features)*.1
