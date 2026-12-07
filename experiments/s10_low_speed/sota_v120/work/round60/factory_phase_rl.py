"""Official-terrain factory-weight fine-tuning with motion-preserving BC prior."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from rsl_rl.models import MLPModel
from isaaclab.managers import RewardTermCfg
from s10_policy import load_baseline
from factory_phase_policy import phase_features,phase_weight
from factory_objectives import joint_load,directed_progress,state
from s10_heat_integral import PhysicsTorqueIntegral
ROOT=Path(__file__).resolve().parent.parent


class FactoryPhaseRslActor(MLPModel):
    def __init__(self,*args,baseline_path,**kwargs):
        super().__init__(*args,**kwargs)
        self.factory=load_baseline(baseline_path)
        for parameter in self.factory.parameters():parameter.requires_grad_(False)
    def _get_latent_dim(self):return 66
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=MLPModel.get_latent(self,obs,masks,hidden_state)
        reference=self.mlp(phase_features(raw));original=self.factory(raw[:,:57]);weight=phase_weight(raw)
        output=original+weight*(reference-original)
        if stochastic_output:
            self.distribution.update(output);return self.distribution.sample()
        return output


def ripple(env):
    v,mean=state(env)
    return torch.clamp((v[:,:2]-mean[:,:2]).square().sum(-1)/.05**2,max=50.)


def mean_drift(env):
    _,mean=state(env)
    return torch.clamp(mean[:,0].square()/.01**2+mean[:,2].square()/.02**2,max=50.)


def configure_phase_rl(cfg):
    cfg.scene.terrain.terrain_generator.num_cols=50
    cfg.rewards.heat_excess=None;cfg.rewards.joint_excess=None
    cfg.rewards.factory_load=RewardTermCfg(func=joint_load,weight=-1.)
    cfg.rewards.factory_progress=RewardTermCfg(func=directed_progress,weight=10.)
    cfg.rewards.factory_ripple=RewardTermCfg(func=ripple,weight=-1.5)
    cfg.rewards.factory_mean_drift=RewardTermCfg(func=mean_drift,weight=-.5)
    cfg.training_repeated_pushes=True
    return cfg


def train_phase_rl(env,a,opts):
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    sys.path.insert(0,str(ROOT/'rl_training/scripts/reinforcement_learning/rsl_rl'))
    import cli_args
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
    config=DeeproboticsS10RoughPPORunnerCfg();config.seed=a.seed;config.save_interval=100
    config.obs_groups={'actor':['policy','phase_state','torque_state'],'critic':['critic','phase_state','torque_state']}
    config.actor.update(class_name='factory_phase_rl:FactoryPhaseRslActor',baseline_path=a.baseline)
    config.actor['distribution_cfg']['init_std']=.015
    config.critic['hidden_dims']=[256,128,64]
    config.algorithm.learning_rate=1.e-5;config.algorithm.schedule='fixed';config.algorithm.entropy_coef=.00001
    cfg=cli_args.convert_rsl_rl_cfg_dict(config.to_dict());dump_yaml(str(Path(a.output)/'agent.yaml'),cfg)
    env._factory_heat=PhysicsTorqueIntegral(env);env._factory_heat.enabled=True
    env._factory_heat_previous=torch.zeros_like(env._factory_heat.sum_squared)
    env._factory_heat_count=torch.zeros_like(env._factory_heat.count)
    runner=OnPolicyRunner(RslRlVecEnvWrapper(env,clip_actions=100.),cfg,log_dir=a.output,device=env.device)
    source=torch.load(a.checkpoint,map_location=env.device,weights_only=False)
    resumed='factory.mlp.0.weight' in source['actor_state_dict']
    if resumed:runner.load(a.checkpoint)
    else:
        runner.alg.actor.mlp.load_state_dict({k.removeprefix('mlp.'):v for k,v in source['actor_state_dict'].items() if k.startswith('mlp.')})
        with torch.no_grad():runner.alg.actor.distribution.log_std_param.copy_(source['actor_state_dict']['distribution.log_std_param'])
        current=runner.alg.critic.state_dict()
        for key,value in source['critic_state_dict'].items():
            if key not in current:continue
            if current[key].shape==value.shape:current[key].copy_(value)
            elif key=='mlp.0.weight' and current[key].shape[0]==value.shape[0]:
                current[key].zero_();current[key][:,:value.shape[1]]=value
        runner.alg.critic.load_state_dict(current)
    old_save=runner.alg.save
    def save():
        result=old_save();result.update(phase_conditioned=True,phase_reference=True,recovery_profile=opts.clock_recovery,
            source_factory_checkpoint=a.checkpoint,bc_prior_weight=20.)
        return result
    runner.alg.save=save
    if not resumed:
        initial=save();initial['iter']=0;torch.save(initial,str(Path(a.output)/'initial.pt'))
        for parameter in runner.alg.actor.parameters():parameter.requires_grad_(False)
        for group in runner.alg.optimizer.param_groups:group['lr']=3.e-4
        runner.learn(a.critic_warmup,init_at_random_ep_len=True)
        runner.current_learning_iteration+=1
    for name,parameter in runner.alg.actor.named_parameters():parameter.requires_grad_(not name.startswith('factory.'))
    runner.alg.learning_rate=1.e-5
    for group in runner.alg.optimizer.param_groups:group['lr']=1.e-5
    # Offline prior is sampled from two independent physics engines.
    pools=[]
    for folder in ['round82_raw_history','round84_mujoco_history']:
        directory=ROOT/'datasets'/folder;manifest=json.loads((directory/'manifest.json').read_text());rows=[]
        for info in manifest['files']:
            data=np.load(directory/info['path']);keep=data['active']&(((data['robot_id']//5)%5)!=4)
            rows.append(data['observation'][keep])
        pools.append(torch.from_numpy(np.concatenate(rows)).to(env.device))
    teacher=torch.jit.load(str(ROOT/'artifacts/phase_v59_full/policy_jit.pt'),map_location=env.device).eval()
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
            x[:,41:57]+=torch.randn(1024,16,device=env.device)*.08
            with torch.no_grad():target=teacher(x)
            loss=((runner.alg.actor.mlp(phase_features(x))-target).square()*dimensions).mean()
            grads=torch.autograd.grad(loss,parameters)
        for parameter,gradient in zip(parameters,grads):
            if parameter.grad is None:parameter.grad=20.*gradient
            else:parameter.grad.add_(gradient,alpha=20.)
        torch.nn.utils.clip_grad_norm_(list(runner.alg.actor.parameters())+list(runner.alg.critic.parameters()),1.)
        updates+=1
        if updates%100==0:print('BC_PRIOR',updates,float(loss),flush=True)
    handle=runner.alg.optimizer.register_step_pre_hook(preserve_motion)
    runner.learn(a.iterations,init_at_random_ep_len=True)
    handle.remove()
