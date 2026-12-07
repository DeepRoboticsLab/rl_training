"""Repeatable 30 N / 3 Nm, 120 ms physical pushes, with opposite signs."""
import torch


def apply_push(env,step,dt):
    events={round(t/dt):(axis,magnitude) for t,axis,magnitude in [(10.,1,30.),(20.,0,30.),(26.,5,3.)]}
    events.update({round((t+.12)/dt):(-1,0.) for t in [10.,20.,26.]})
    if step not in events:return
    robot=env.scene['robot']
    if not hasattr(env,'_push_base_id'):
        env._push_base_id=robot.find_bodies('base_link')[0]
    axis,magnitude=events[step]
    force=torch.zeros((env.num_envs,1,3),device=env.device)
    torque=torch.zeros_like(force)
    sign=torch.where(torch.arange(env.num_envs,device=env.device)%2==0,1.,-1.)
    if axis in [0,1]:force[:,0,axis]=magnitude*sign
    elif axis==5:torque[:,0,2]=magnitude*sign
    robot.set_external_force_and_torque(force,torque,body_ids=env._push_base_id,is_global=True)
