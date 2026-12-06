"""Training-only privileged objectives; factory actor still receives 57 values."""
import torch


def state(env):
    counter=env.common_step_counter;robot=env.scene['robot']
    v=torch.cat([robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3]],-1)
    if not hasattr(env,'_factory_mean_counter'):
        env._factory_mean_counter=-1;env._factory_mean=v.clone();env._factory_episode=env.episode_length_buf.clone()
    if env._factory_mean_counter!=counter:
        if getattr(env.cfg,'training_repeated_pushes',False):
            from s10_disturbance import apply_push
            apply_push(env,counter%round(30./env.step_dt),env.step_dt)
        reset=env.episode_length_buf<env._factory_episode
        env._factory_mean=torch.where(reset[:,None],v,env._factory_mean+.02*(v-env._factory_mean))
        env._factory_episode=env.episode_length_buf.clone();env._factory_mean_counter=counter
    return v,env._factory_mean


def tracking_cost(env):
    v,_=state(env);c=env.command_manager.get_command('base_velocity')
    return (torch.sqrt(1.+((v-c)/.05).square())-1.).sum(-1)


def mean_tracking(env):
    _,v=state(env);c=env.command_manager.get_command('base_velocity')
    # Normalize the two translation coordinates and yaw independently.
    return torch.exp(-(v[:,:2]-c[:,:2]).square().sum(-1)/.03**2)+torch.exp(-(v[:,2]-c[:,2]).square()/.04**2)


def yaw_cost(env):
    v,_=state(env);c=env.command_manager.get_command('base_velocity')
    return torch.clamp((v[:,2]-c[:,2]).square()/.08**2,max=50.)


def reverse_cost(env):
    v,_=state(env);c=env.command_manager.get_command('base_velocity')
    axis=c.abs().argmax(-1);index=torch.arange(env.num_envs,device=env.device)
    return torch.clamp(-v[index,axis]/.05,min=0.,max=5.)*(c.abs().amax(-1)>.01)


def directed_progress(env):
    v,mean=state(env);c=env.command_manager.get_command('base_velocity')
    axis=c.abs().argmax(-1);index=torch.arange(env.num_envs,device=env.device)
    target=c[index,axis]
    return torch.clamp(mean[index,axis]/target.clamp(min=.025),min=-2.,max=1.)*(target>.01)


def orthogonal_drift(env):
    v,_=state(env);c=env.command_manager.get_command('base_velocity')
    axis=c.abs().argmax(-1);mask=torch.ones_like(v)
    mask[torch.arange(env.num_envs,device=env.device),axis]=0.
    return torch.clamp((v.square()*mask).sum(-1)/.025**2,max=100.)


def joint_load(env):
    h=env._factory_heat
    count=(h.count-env._factory_heat_count).clamp(min=1)
    squared=((h.sum_squared-env._factory_heat_previous)/count).float()
    env._factory_heat_previous.copy_(h.sum_squared);env._factory_heat_count.copy_(h.count)
    # Penalize every motor as well as the largest load, in absolute physical Nm.
    return squared.mean(-1)/9.+squared.amax(-1)/25.


def reset_course(env,env_ids,pose_range=None,velocity_range=None,asset_cfg=None):
    from isaaclab.utils.warp import raycast_mesh
    from isaaclab.utils.math import quat_from_euler_xyz
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    robot=env.scene['robot'];n=len(env_ids);state=robot.data.default_root_state[env_ids].clone()
    state[:,:3]+=env.scene.env_origins[env_ids]
    gen=env.cfg.scene.terrain.terrain_generator
    columns=env.scene.terrain.terrain_types[env_ids].float()/gen.num_cols+.001
    names=list(gen.sub_terrains);cdf=torch.tensor([gen.sub_terrains[k].proportion for k in names],device=env.device).cumsum(0)
    selected=(columns[:,None]>=cdf[None,:]).sum(-1)
    edge=torch.where(selected==names.index('pyramid_stairs'),1.5,1.)
    flat=selected==names.index('flat')
    state[:,0]+=torch.empty(n,device=env.device).uniform_(-.2,.2)
    offset=torch.where(torch.rand(n,device=env.device)<.5,-edge-.45,edge-.45)
    state[:,1]+=torch.where(flat,torch.empty(n,device=env.device).uniform_(-.5,.5),offset)
    starts=state[:,:3].clone();starts[:,2]+=20.;directions=torch.zeros_like(starts);directions[:,2]=-1.
    mesh=env.scene['height_scanner_base'].meshes[env.cfg.scene.height_scanner_base.mesh_prim_paths[0]]
    hits=raycast_mesh(starts,directions,mesh)[0]
    if not torch.isfinite(hits).all():raise RuntimeError('Training spawn missed terrain')
    state[:,2]=hits[:,2]+.45
    angles=torch.empty(n,3,device=env.device).uniform_(-.025,.025)
    state[:,3:7]=quat_from_euler_xyz(angles[:,0],angles[:,1],angles[:,2]);state[:,7:]=0.
    robot.write_root_state_to_sim(state,env_ids=env_ids)
