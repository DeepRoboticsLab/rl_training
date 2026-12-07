"""Full native-MLP continuation from v110, on official terrain and pushes."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from rsl_rl.models import MLPModel
from isaaclab.managers import RewardTermCfg
from s10_policy import load_baseline,CalibratedPolicy
from factory_phase_policy import phase_features,axis_weights,FactoryPhaseActor
from support_estimator import ReferenceEligibilityEstimator
from factory_phase_rl import configure_phase_rl as old_configure
from factory_objectives import joint_load
from s10_heat_integral import PhysicsTorqueIntegral
ROOT=Path(__file__).resolve().parent.parent


def combined_push(env,step,dt):
    starts=[round(t/dt) for t in [10.,20.,26.]]
    ends=[round((t+.12)/dt) for t in [10.,20.,26.]]
    if step not in starts+ends:return
    robot=env.scene['robot'];ids=robot.find_bodies('base_link')[0]
    force=torch.zeros((env.num_envs,1,3),device=env.device);torque=torch.zeros_like(force)
    if step in starts:
        index=torch.arange(env.num_envs,device=env.device)
        sign=torch.where(index%2==0,1.,-1.)
        reverse=-1. if step==starts[1] else 1.
        if step!=starts[2]:
            force[:,0,1]=30.*sign*reverse
            force[:,0,0]=30.*sign*reverse*(index%4>=2)
        torque[:,0,2]=3.*sign*reverse*((index%4>=2)|(step==starts[2]))
    robot.set_external_force_and_torque(force,torque,body_ids=ids,is_global=True)


class ContinuationActor(MLPModel):
    def _get_latent_dim(self):return 66
    def __init__(self,*args,baseline_path,source_path,**kwargs):
        super().__init__(*args,**kwargs)
        cp=torch.load(source_path,map_location='cpu',weights_only=False)
        self.mlp.load_state_dict({k.removeprefix('mlp.'):v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')})
        self.factory=load_baseline(baseline_path)
        cal=cp['forward_calibration']
        self.forward_actor=CalibratedPolicy(copy.deepcopy(self.factory),cal['best_commands'],cal['action_parameters'])
        self.eligibility=ReferenceEligibilityEstimator();self.eligibility.load_state_dict(cp['eligibility_state_dict'])
        for module in [self.factory,self.forward_actor,self.eligibility]:
            for parameter in module.parameters():parameter.requires_grad_(False)
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=MLPModel.get_latent(self,obs,masks,hidden_state)
        x,w=axis_weights(raw,.24,.30)
        w=w*torch.clamp((self.eligibility(raw)-.2)/.6,0.,1.)
        base=(1.-x)*self.factory(raw[:,:57])+x*self.forward_actor(raw[:,:57])
        output=(1.-w)*base+w*self.mlp(phase_features(raw))
        if stochastic_output:
            self.distribution.update(output);return self.distribution.sample()
        return output


def motor_load(env):
    h=env._factory_heat
    count=(h.count-env._factory_heat_count).clamp(min=1)
    squared=((h.sum_squared-env._factory_heat_previous)/count).float()
    env._factory_heat_previous.copy_(h.sum_squared);env._factory_heat_count.copy_(h.count)
    ratio=squared/env._continuation_motor_budget.square()
    excess=(ratio-1.).clamp(0.,16.)
    return .3*ratio.mean(-1)+excess.square().mean(-1)+.5*excess.amax(-1).square()


def physical_target_step(env):
    delta=env.action_manager.action-env.action_manager.prev_action
    scale=torch.tensor([.125,.25,.25]*4+[5.]*4,device=env.device)
    # Policy action order is legs interleaved, followed by four wheels.
    norm=torch.tensor([.08]*12+[1.2]*4,device=env.device)
    return ((delta*scale/norm).square().clamp(max=25.)).mean(-1)


def configure_phase_rl(cfg):
    cfg=old_configure(cfg)
    cfg.rewards.factory_load=RewardTermCfg(func=motor_load,weight=-1.)
    cfg.rewards.physical_target_step=RewardTermCfg(func=physical_target_step,weight=-.25)
    cfg.rewards.factory_progress.weight=12.
    cfg.rewards.factory_ripple.weight=-2.
    cfg.rewards.factory_mean_drift.weight=-1.
    cfg.episode_length_s=36.
    return cfg


def train_phase_rl(env,a,opts):
    import s10_disturbance
    s10_disturbance.apply_push=combined_push
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    sys.path.insert(0,str(ROOT/'rl_training/scripts/reinforcement_learning/rsl_rl'))
    import cli_args
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
    config=DeeproboticsS10RoughPPORunnerCfg();config.seed=a.seed;config.save_interval=100
    config.obs_groups={'actor':['policy','phase_state','torque_state'],'critic':['critic','phase_state','torque_state']}
    config.actor.update(class_name='robust_phase_rl:ContinuationActor',baseline_path=a.baseline,source_path=a.checkpoint)
    config.actor['distribution_cfg']['init_std']=.01
    config.critic['hidden_dims']=[256,128,64]
    config.algorithm.learning_rate=1.e-5;config.algorithm.schedule='fixed';config.algorithm.entropy_coef=.00001
    cfg=cli_args.convert_rsl_rl_cfg_dict(config.to_dict());out=Path(a.output);dump_yaml(str(out/'agent.yaml'),cfg)
    env._factory_heat=PhysicsTorqueIntegral(env);env._factory_heat.enabled=True
    env._factory_heat_previous=torch.zeros_like(env._factory_heat.sum_squared)
    env._factory_heat_count=torch.zeros_like(env._factory_heat.count)
    old=json.loads((ROOT/'results/round110_final_y/metrics.json').read_text())
    # These old cases are now training references. New final holdouts are separate.
    values=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in old if r['tag']=='v59'])
    budget=np.maximum(np.quantile(values,.9,axis=0),np.array([1.]*12+[.25]*4))
    # Heat integral follows robot.joint_names, so reorder the policy-order budget.
    names=[leg+'_'+joint+'_joint' for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]+[leg+'_wheel_joint' for leg in ['fl','fr','hl','hr']]
    robot_names=env.scene['robot'].joint_names
    env._continuation_motor_budget=torch.tensor([budget[names.index(name)] for name in robot_names],device=env.device)
    runner=OnPolicyRunner(RslRlVecEnvWrapper(env,clip_actions=100.),cfg,log_dir=a.output,device=env.device)
    parent=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    critic=torch.load(ROOT/'runs/round89_factory_phase_official_dt002/model_1079.pt',map_location=env.device,weights_only=False)
    runner.alg.critic.load_state_dict(critic['critic_state_dict'])
    initial_error=max(float((runner.alg.actor.mlp.state_dict()[k]-v.to(env.device)).abs().max())
        for k,v in {k.removeprefix('mlp.'):v for k,v in parent['actor_state_dict'].items() if k.startswith('mlp.')}.items())
    assert initial_error==0.,initial_error
    old_save=runner.alg.save
    def save():
        result=old_save();result.update(phase_conditioned=True,phase_reference=True,recovery_profile='terrain',
            forward_calibration=parent['forward_calibration'],eligibility_state_dict=parent['eligibility_state_dict'],
            deployment_metadata=parent.get('deployment_metadata'),tilt_guard=[.24,.30],
            continuation_parent_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
            training='round112 full native v110 weight continuation; BC20; official terrain20%; flat80%; per-motor budgets; physical target-step cost',
            publication_hold=True)
        return result
    runner.alg.save=save
    initial=save();initial['iter']=0;torch.save(initial,out/'initial.pt')
    (out/'initialization.json').write_text(json.dumps({'source':a.checkpoint,'native_weight_max_error':initial_error,
        'critic_source':'round89/model_1079','optimizer':'fresh Adam; actor weights retained','joint_budget_Nm_policy_order':budget.tolist()},indent=2))
    for parameter in runner.alg.actor.parameters():parameter.requires_grad_(False)
    for group in runner.alg.optimizer.param_groups:group['lr']=3.e-4
    runner.learn(a.critic_warmup,init_at_random_ep_len=True);runner.current_learning_iteration+=1
    for name,parameter in runner.alg.actor.named_parameters():
        parameter.requires_grad_(name.startswith('mlp.') or name.startswith('distribution.'))
    runner.alg.learning_rate=1.e-5
    for group in runner.alg.optimizer.param_groups:group['lr']=1.e-5
    pools=[]
    for folder in ['round82_raw_history','round84_mujoco_history']:
        directory=ROOT/'datasets'/folder;manifest=json.loads((directory/'manifest.json').read_text());rows=[]
        for info in manifest['files']:
            data=np.load(directory/info['path']);keep=data['active']&(((data['robot_id']//5)%5)!=4)
            rows.append(data['observation'][keep])
        pools.append(torch.from_numpy(np.concatenate(rows)).to(env.device))
    teacher=FactoryPhaseActor().to(env.device).eval()
    teacher.load_state_dict({k:v for k,v in parent['actor_state_dict'].items() if k.startswith('mlp.')})
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    dimensions=torch.tensor([1.]*12+[5.]*4,device=env.device)
    parameters=list(runner.alg.actor.mlp.parameters());updates=0
    def preserve_motion(optimizer,args,kwargs):
        nonlocal updates
        with torch.enable_grad():
            raw=torch.cat([pool[torch.randint(len(pool),(512,),device=env.device)] for pool in pools])
            x=torch.zeros(1024,76,device=env.device);x[:,:57]=raw
            x[:,57]=torch.rand(1024,device=env.device);x[:,58]=1.
            x[:,59]=(torch.randn(1024,device=env.device)*.15).clamp(-.5,.5)
            x[:,41:57]+=torch.randn(1024,16,device=env.device)*.05
            with torch.no_grad():
                before=x.clone();after=x.clone();before[:,57]-=.01;after[:,57]+=.01
                target=.25*teacher(before)+.5*teacher(x)+.25*teacher(after)
            loss=((runner.alg.actor.mlp(phase_features(x))-target).square()*dimensions).mean()
            grads=torch.autograd.grad(loss,parameters)
        for parameter,gradient in zip(parameters,grads):
            if parameter.grad is None:parameter.grad=20.*gradient
            else:parameter.grad.add_(gradient,alpha=20.)
        torch.nn.utils.clip_grad_norm_(list(runner.alg.actor.parameters())+list(runner.alg.critic.parameters()),1.)
        updates+=1
        if updates%100==0:print('CONTINUATION_BC',updates,float(loss),flush=True)
    handle=runner.alg.optimizer.register_step_pre_hook(preserve_motion)
    runner.learn(a.iterations,init_at_random_ep_len=True);handle.remove()
