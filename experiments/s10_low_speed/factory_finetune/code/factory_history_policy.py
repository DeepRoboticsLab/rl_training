"""Factory MLP with a short sensor history; current-frame factory initialization."""
import torch
from torch import nn


class HistoryActor(nn.Module):
    def __init__(self,dimension):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(dimension,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),
            nn.Linear(256,128),nn.ELU(),nn.Linear(128,16))
    def forward(self,x):return self.mlp(x)


class HistoryComposite(nn.Module):
    def __init__(self,original,low):super().__init__();self.original=original;self.low=low
    def forward(self,history):
        obs=history[:,-57:];c=obs[:,6:9];absolute=c.abs()
        speed=absolute.amax(-1,keepdim=True)
        w=torch.clamp((.20-speed)/.08,0.,1.);w=w*w*(3.-2.*w)
        start=torch.clamp(speed/.015,0.,1.);w=w*start*start*(3.-2.*start)
        others=torch.stack([absolute[:,1:3].amax(-1),torch.stack([absolute[:,0],absolute[:,2]],-1).amax(-1),absolute[:,:2].amax(-1)],-1)
        direction=torch.clamp((c-others)/.015,0.,1.);pure=torch.clamp((.02-others)/.01,0.,1.)
        w=w*(direction*pure).amax(-1,keepdim=True)
        return (1.-w)*self.original(obs)+w*self.low(history)


class HistoryBuffer:
    def __init__(self,frames,stride):
        self.frames=frames;self.stride=stride;self.buffer=None
    def update(self,obs):
        if self.frames==1:return obs
        length=(self.frames-1)*self.stride+1
        if self.buffer is None:self.buffer=obs[None].repeat(length,1,1)
        else:self.buffer=torch.cat([self.buffer[1:],obs[None]],0)
        return self.buffer[::self.stride].permute(1,0,2).flatten(1)


def history_for_model(path):
    import onnx
    from pathlib import Path
    model=onnx.load(str(Path(path).with_name('policy.onnx')))
    props={p.key:p.value for p in model.metadata_props}
    return HistoryBuffer(int(props.get('history_frames',1)),int(props.get('history_stride',1)))
