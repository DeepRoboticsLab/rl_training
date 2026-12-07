"""Continuous feedback selection using the existing factory-derived weights."""
import torch
from history_policy import HistoryLow
from sota_policy import torque_features


def smooth(x):
    x=x.clamp(0.,1.);return x*x*(3.-2.*x)


class SmoothLow(HistoryLow):
    def forward(self,current,velocity):
        signal=velocity-current[:,6:8] if self.velocity_error else velocity
        if self.lateral_only:
            others=torch.maximum(current[:,6:7].abs(),current[:,8:9].abs())
            weight=smooth(current[:,7:8]/.015)*smooth((.02-others)/.01)
            signal=signal*weight
        return self.mlp(torch.cat([torque_features(current),signal/.1],-1))
