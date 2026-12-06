"""S10 deployment-compatible actors (57 observations, 16 actions)."""
from pathlib import Path
import torch
from torch import nn
import onnx
from onnx import numpy_helper


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(57, 512), nn.ELU(), nn.Linear(512, 256),
                                 nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16))

    def forward(self, obs):
        return self.mlp(obs)


def load_baseline(path, device='cpu'):
    graph = onnx.load(str(path))
    expected = ['Gemm', 'Elu', 'Gemm', 'Elu', 'Gemm', 'Elu', 'Gemm']
    assert [n.op_type for n in graph.graph.node] == expected, 'Unsupported baseline graph'
    arrays = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in graph.graph.initializer}
    actor = Actor()
    actor.load_state_dict({k: arrays[k.replace('mlp.', 'actor.')] for k in actor.state_dict()})
    return actor.to(device).eval()


class CompositePolicy(nn.Module):
    """Frozen original outside low speed; a continuous transition over 0.12--0.20.

    All three command components use SI units and occupy obs[6:9]. The original
    actor is also retained at zero; the low branch fades in over 0--0.015.
    """
    def __init__(self, baseline, low_speed):
        super().__init__()
        self.baseline = baseline
        self.low_speed = low_speed

    def forward(self, obs):
        command=obs[:,6:9]
        absolute=command.abs()
        speed = torch.amax(absolute, dim=-1, keepdim=True)
        weight = torch.clamp((0.20 - speed) / 0.08, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)
        stop_weight = torch.clamp(speed / .015, 0.0, 1.0)
        weight = weight * stop_weight * stop_weight * (3.0 - 2.0 * stop_weight)
        # The specialist is trained for task-1's three positive-axis commands.
        # Keep the original policy for negative and genuinely mixed commands.
        others=torch.stack([torch.amax(absolute[:,1:3],-1),
                            torch.amax(torch.stack([absolute[:,0],absolute[:,2]],-1),-1),
                            torch.amax(absolute[:,:2],-1)],-1)
        direction=torch.clamp((command-others)/.015,0.,1.)
        pure=torch.clamp((.02-others)/.01,0.,1.)
        weight=weight*torch.amax(direction*pure,-1,keepdim=True)
        return (1.0-weight)*self.baseline(obs) + weight*self.low_speed(obs)


def checkpoint_actor(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    actor = Actor().to(device)
    weights = state.get('actor_state_dict', state.get('actor', state))
    actor.load_state_dict({k: v for k, v in weights.items() if k.startswith('mlp.')})
    return actor.eval()


class CalibratedPolicy(nn.Module):
    """A physics-trained input adapter around the frozen public actor.

    Only small, predominantly single positive-axis commands use the learned
    correction. Stop, negative commands, and speeds >= 0.15 retain the original
    actor. The adapter is part of the exported ONNX model, not SDK code.
    """
    def __init__(self, baseline, commands, action_parameters=None):
        super().__init__()
        self.baseline=baseline
        self.register_buffer('correction',torch.as_tensor(commands,dtype=torch.float32)/.05-torch.eye(3))
        if action_parameters is None:
            action_parameters=[[1.,0.]]*3
        if any(len(row) not in (2,3) for row in action_parameters):
            raise ValueError('Each axis needs gain, posture and optional hip correction')
        action_parameters=[list(row)+[0.]*(3-len(row)) for row in action_parameters]
        self.register_buffer('action_parameters',torch.as_tensor(action_parameters,dtype=torch.float32))
        self.register_buffer('leg_mask',torch.tensor([1.]*12+[0.]*4))
        self.register_buffer('posture_pattern',torch.tensor([0.,-.5,1.]*2+[0.,.5,-1.]*2+[0.]*4))
        self.register_buffer('hip_pattern',torch.tensor([1.,0.,0.,-1.,0.,0.,1.,0.,0.,-1.,0.,0.]+[0.]*4))

    def forward(self,obs):
        command=obs[:,6:9]
        absolute=torch.abs(command)
        others=torch.stack([torch.amax(absolute[:,1:3],-1),
                            torch.amax(torch.stack([absolute[:,0],absolute[:,2]],-1),-1),
                            torch.amax(absolute[:,:2],-1)],-1)
        direction=torch.clamp((command-others)/.015,0.,1.)
        speed=torch.amax(absolute,-1,keepdim=True)
        start=torch.clamp(speed/.025,0.,1.)
        stop=torch.clamp((.15-speed)/.09,0.,1.)
        bump=start*start*(3.-2.*start)*stop*stop*(3.-2.*stop)
        adjusted=command+bump*torch.matmul(command*direction,self.correction)
        moving=self.baseline(torch.cat([obs[:,:6],adjusted,obs[:,9:]],-1))
        neutral=self.baseline(torch.cat([obs[:,:6],command*0.,obs[:,9:]],-1))
        participation=bump*direction
        gain_delta=torch.matmul(participation,self.action_parameters[:,0:1]-1.)
        posture=torch.matmul(participation,self.action_parameters[:,1:2])
        hip=torch.matmul(participation,self.action_parameters[:,2:3])
        return moving+gain_delta*(moving-neutral)*self.leg_mask+posture*self.posture_pattern+hip*self.hip_pattern
