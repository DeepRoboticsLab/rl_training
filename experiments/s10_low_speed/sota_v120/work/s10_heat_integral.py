"""Integrate the actual clipped/motor-scaled efforts at every physics write."""
import torch


class PhysicsTorqueIntegral:
    def __init__(self,env):
        self.enabled=False
        robot=env.scene['robot']
        self.sum_squared=torch.zeros((env.num_envs,robot.num_joints),device=env.device,dtype=torch.float64)
        self.sum_power=torch.zeros_like(self.sum_squared)
        self.peak=torch.zeros_like(self.sum_squared)
        self.count=torch.zeros(robot.num_joints,device=env.device,dtype=torch.long)
        for actuator in robot.actuators.values():
            original=actuator.compute
            indices=actuator.joint_indices
            def compute(*args,_original=original,_indices=indices,**kwargs):
                result=_original(*args,**kwargs)
                if self.enabled:
                    if result.joint_efforts is None:
                        raise RuntimeError('Physics heat integration requires explicit applied efforts')
                    effort=result.joint_efforts.double()
                    velocity=(kwargs['joint_vel'] if 'joint_vel' in kwargs else args[2]).double()
                    self.sum_squared[:,_indices]+=effort.square()
                    self.sum_power[:,_indices]+=(effort*velocity).abs()
                    self.peak[:,_indices]=torch.maximum(self.peak[:,_indices],effort.abs())
                    self.count[_indices]+=1
                return result
            actuator.compute=compute
