"""Small gravity-aligned hip posture correction using official S10 geometry.

Engineering experiment inspired by load distribution; no thermal guarantee.
Both sagittal links are .18 m and both pitch axes are -Y in the official MJCF.
"""
import torch
from torch import nn


class ProjectedLow(nn.Module):
    def __init__(self, native, front_right_gain, other_gain):
        super().__init__()
        self.native = native
        self.register_buffer('gain', torch.tensor([other_gain, front_right_gain, other_gain, other_gain]))
        self.register_buffer('default', torch.tensor([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65]))
        self.register_buffer('scale', torch.tensor([.125,.25,.25]*4))

    def forward(self, current, velocity):
        actions = self.native(current, velocity)
        target = (self.default + actions[:, :12]*self.scale).reshape(-1,4,3)
        hipx, hipy, knee = target[:,:,0], target[:,:,1], target[:,:,2]
        gravity = current[:,3:6]
        # Inverse of the official hip-X rotation R_x(-hipx).
        gz = torch.sin(hipx)*gravity[:,1:2] + torch.cos(hipx)*gravity[:,2:3]
        gravity_angle = torch.atan2(gravity[:,0:1].expand_as(gz), -gz)
        aligned = gravity_angle - .5*knee
        delta = .06*torch.tanh((aligned-hipy)/.06)*self.gain
        # Retain the learned recovery wrench while fore-aft speed is substantial.
        calm = ((.10-(velocity[:,0:1]-current[:,6:7]).abs())/.07).clamp(0.,1.)
        calm = calm.square()*(3.-2.*calm)
        lateral = ((current[:,7:8]>.005)&(current[:,6:7].abs()<.01)&(current[:,8:9].abs()<.01)).to(actions.dtype)
        delta = delta*calm*lateral
        correction = torch.stack([torch.zeros_like(delta),delta/.25,torch.zeros_like(delta)],-1).reshape(-1,12)
        return torch.cat([actions[:,:12]+correction,actions[:,12:]],-1)
