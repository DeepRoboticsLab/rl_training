"""Wheel-support estimator from deployment-measured state only."""
import torch
from torch import nn


class FootSupportEstimator(nn.Module):
    def __init__(self):
        super().__init__();self.mlp=nn.Sequential(nn.Linear(73,64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,4))
    def forward(self,obs):
        features=torch.cat([obs[:,:57],obs[:,60:76]*5.],-1)
        return torch.sigmoid(self.mlp(features))


class ReferenceEligibilityEstimator(nn.Module):
    """Whether the flat-ground reference can engage, not a contact counter."""
    def __init__(self):
        super().__init__();self.mlp=nn.Sequential(nn.Linear(73,64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,1))
    def forward(self,obs):
        # Command values and phase are deliberately excluded: the decision must
        # describe physical support, including immediately after a new command.
        raw=torch.cat([obs[:,:6],torch.zeros_like(obs[:,6:9]),obs[:,9:57]],-1)
        return torch.sigmoid(self.mlp(torch.cat([raw,obs[:,60:76]*5.],-1)))
