"""Paper-inspired smoothness and gait-averaged hotspot load ablations.

This is not a calibrated S10 thermal model. Published heat-identification
coefficients for other robots are deliberately not imported.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
import onnx
import torch
from rsl_rl.models import MLPModel
from isaaclab.managers import RewardTermCfg,ObservationTermCfg,ObservationGroupCfg
from isaaclab.envs.mdp import UniformVelocityCommand,UniformVelocityCommandCfg
from isaaclab.utils import configclass
from s10_policy import load_baseline,CalibratedPolicy
from factory_phase_policy import FactoryPhaseActor,phase_features
from support_estimator import ReferenceEligibilityEstimator
from factory_phase_rl import configure_phase_rl as old_configure
from factory_objectives import state,reverse_cost,mean_tracking
from s10_heat_integral import PhysicsTorqueIntegral
from s10_phase_clock import PhaseClockTorch
from sota_policy import torque_features,combine
from history_policy import unpack_deployment
from velocity_model import VelocityEstimator
ROOT=Path(__file__).resolve().parent.parent
VARIANT=os.environ.get('S10_SOTA_VARIANT','combined')
assert VARIANT in ['coverage','smooth','combined']
MOTION_FOCUSED=os.environ.get('S10_MOTION_FOCUSED','0')=='1'
VELOCITY_ERROR=os.environ.get('S10_VELOCITY_ERROR','0')=='1'
ADAPTER_START=int(os.environ.get('S10_ADAPTER_START','66'));assert ADAPTER_START in [66,82]


def parent_metadata():
    return {m.key:m.value for m in onnx.load(str(ROOT/'artifacts/round109_eligible/policy.onnx')).metadata_props}


class BalancedCommand(UniformVelocityCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids);n=len(env_ids)
        axis=torch.multinomial(torch.tensor([.075,.85,.075],device=self.device),n,replacement=True)
        speed=torch.empty(n,device=self.device).uniform_(.03,.07)
        speed[torch.rand(n,device=self.device)<.8]=.05
        speed[torch.rand(n,device=self.device)<.1]=0.
        self.vel_command_b[env_ids]=0.;self.vel_command_b[env_ids,axis]=speed
        self.is_standing_env[env_ids]=False;self.is_heading_env[env_ids]=False


@configclass
class BalancedCommandCfg(UniformVelocityCommandCfg):
    class_type:type=BalancedCommand


def clock_observation(env):
    counter=env.common_step_counter
    if not hasattr(env,'_sota_clock'):
        recovery={'trigger_tilt':.3,'settle_tilt':.22,'settle_gyro':.4,'settle_s':.3,
            'tilt_filter_tau_s':.5,'filtered_trigger_tilt':.1,'filtered_settle_tilt':.06}
        env._sota_clock=PhaseClockTorch(env.num_envs,env.device,env.cfg.lateral_period,activation_time=0.,
            yaw_enabled=True,yaw_period=env.cfg.sota_yaw_period,reset_on_mode_change=True,
            recovery=recovery,preserve_heading_on_recovery=True)
        env._sota_clock_counter=-1
    if counter!=env._sota_clock_counter:
        robot=env.scene['robot'];q=robot.data.root_quat_w
        yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
        obs=torch.zeros(env.num_envs,57,device=env.device)
        obs[:,:3]=robot.data.root_ang_vel_b*.25;obs[:,3:6]=robot.data.projected_gravity_b
        obs[:,6:9]=env.command_manager.get_command('base_velocity')
        reset=env.episode_length_buf==0
        env._sota_clock.active[reset]=False;env._sota_clock.recovering[reset]=False
        env._sota_clock.settled[reset]=0;env._sota_clock.elapsed[reset]=0.
        env._sota_clock.filtered_gravity[reset]=0.
        env._sota_clock_state=env._sota_clock.update(obs,yaw,0.)
        env._sota_clock_counter=counter
    return env._sota_clock_state



def measured_frame(env):
    values=[]
    for term in env.cfg.history_frame_terms:
        value=term.func(env,**term.params).clone()
        assert term.modifiers is None
        if env.cfg.history_frame_corruption and term.noise is not None:
            value=term.noise.func(value,term.noise)
        if term.clip is not None:value=value.clip_(*term.clip)
        if term.scale is not None:value=value.mul_(term.scale)
        values.append(value)
    result=torch.cat(values,-1)
    assert result.shape[-1]==57,result.shape
    return result


@configclass
class HistoryObservationCfg(ObservationGroupCfg):
    state=ObservationTermCfg(func=measured_frame,history_length=10,flatten_history_dim=True)
    def __post_init__(self):
        self.concatenate_terms=True;self.enable_corruption=False


def repeat_history(current):
    return torch.cat([current[:,:57].repeat(1,10),current[:,57:76]],-1)


class SotaActor(MLPModel):
    def _get_latent_dim(self):return 84
    def __init__(self,*args,baseline_path,source_path,**kwargs):
        super().__init__(*args,**kwargs)
        cp=torch.load(source_path,map_location='cpu',weights_only=False)
        source={k.removeprefix('mlp.'):v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')}
        current=self.mlp.state_dict()
        for name,value in source.items():
            if name=='0.weight':current[name].zero_();current[name][:,:value.shape[1]]=value
            else:current[name].copy_(value)
        self.mlp.load_state_dict(current)
        self.factory=load_baseline(baseline_path);cal=cp['forward_calibration']
        self.forward_actor=CalibratedPolicy(copy.deepcopy(self.factory),cal['best_commands'],cal['action_parameters'])
        self.eligibility=ReferenceEligibilityEstimator();self.eligibility.load_state_dict(cp['eligibility_state_dict'])
        estimation=torch.load(ROOT/'runs/round116_velocity_h10/best.pt',map_location='cpu',weights_only=False)
        self.estimator=VelocityEstimator(10);self.estimator.load_state_dict(estimation['state_dict'])
        self.estimator.eval()
        self.protected_actor=FactoryPhaseActor()
        protected={k:v.clone() for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')}
        protected['mlp.0.weight']=protected['mlp.0.weight'][:,:66].clone()
        self.protected_actor.load_state_dict(protected)
        for module in [self.factory,self.forward_actor,self.eligibility,self.estimator,self.protected_actor]:
            for parameter in module.parameters():parameter.requires_grad_(False)
    def native_features(self,full):
        current,history=unpack_deployment(full)
        with torch.no_grad():velocity=self.estimator(history).clamp(-1.,1.)
        signal=velocity-current[:,6:8]
        return torch.cat([torque_features(current),signal/.1],-1)
    def low_action(self,full):return self.mlp(self.native_features(full))
    def raw_action(self,raw):
        current,_=unpack_deployment(raw)
        active=(current[:,7:8]>.005)&(current[:,6:7].abs()<.01)&(current[:,8:9].abs()<.01)
        low=torch.where(active,self.low_action(raw),self.protected_actor(current))
        return combine(current,low,self.factory(current[:,:57]),
            self.forward_actor(current[:,:57]),self.eligibility(current))
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        raw=MLPModel.get_latent(self,obs,masks,hidden_state);output=self.raw_action(raw)
        if stochastic_output:
            self.distribution.update(output);return self.distribution.sample()
        return output


def drift(env):
    _,mean=state(env);cmd=env.command_manager.get_command('base_velocity')
    axis=cmd.abs().argmax(-1);mask=torch.ones_like(mean)
    mask[torch.arange(env.num_envs,device=env.device),axis]=0.
    scale=torch.tensor([.005,.005,.01],device=env.device)
    return ((mean/scale).square()*mask).sum(-1).clamp(max=50.)


def instantaneous_tracking(env):
    v,_=state(env);cmd=env.command_manager.get_command('base_velocity')
    return (torch.sqrt(1.+((v-cmd)/.05).square())-1.).sum(-1)


def motor_load(env):
    h=env._factory_heat;count=(h.count-env._factory_heat_count).clamp(min=1)
    squared=((h.sum_squared-env._factory_heat_previous)/count).float()
    env._factory_heat_previous.copy_(h.sum_squared);env._factory_heat_count.copy_(h.count)
    ratio=squared/env._continuation_motor_budget.square()
    if not hasattr(env,'_constraint_ema'):
        env._constraint_ema=ratio.clone();env._constraint_episode=env.episode_length_buf.clone()
    reset=env.episode_length_buf<env._constraint_episode
    env._constraint_ema=torch.where(reset[:,None],ratio,env._constraint_ema+
        env.step_dt/(1.+env.step_dt)*(ratio-env._constraint_ema))
    env._constraint_episode=env.episode_length_buf.clone()
    command=env.command_manager.get_command('base_velocity')
    active=(command[:,1]>.01)&(command[:,0].abs()<.01)&(command[:,2].abs()<.01)
    steady=active&(env.scene['robot'].data.projected_gravity_b[:,:2].norm(dim=-1)<.3)
    if hasattr(env,'_sota_clock_state'):steady&=env._sota_clock_state[:,1]>.8
    else:steady&=False
    load=env._constraint_ema.clamp(0.,100.)
    if env._dual_active and env.common_step_counter%24==0 and bool(steady.any()):
        error=(load[steady].mean(0)-1.).to(env._joint_error_ema.dtype)
        previous=env._joint_error_ema.clone()
        env._joint_error_ema.lerp_(error,.1)
        env._joint_integral.add_(.002*env._joint_error_ema).clamp_(0.,.4)
        derivative=(env._joint_error_ema-previous).clamp(min=0.)
        env._joint_dual.copy_((env._joint_integral+.03*env._joint_error_ema.clamp(min=0.)+.1*derivative).clamp(0.,.4))
        if env.common_step_counter%1200==0:
            print('JOINT_CONSTRAINTS',env.common_step_counter,'weights',env._joint_dual.tolist(),
                'normalized_excess',env._joint_error_ema.tolist(),flush=True)
    cost=((load-1.).clamp(min=0.)*env._joint_dual).sum(-1)+.01*load.mean(-1)
    return cost.clamp(max=50.)*active


def configure_phase_rl(cfg):
    cfg=old_configure(cfg)
    cfg.history_frame_terms=[copy.deepcopy(value) for value in vars(cfg.observations.policy).values() if isinstance(value,ObservationTermCfg)]
    cfg.history_frame_corruption=cfg.observations.policy.enable_corruption
    cfg.observations.policy=HistoryObservationCfg()
    metadata=parent_metadata()
    cfg.sota_yaw_period=float(metadata.get('yaw_phase_period_s',metadata['phase_period_s']))
    cfg.commands.base_velocity=BalancedCommandCfg(asset_name='robot',resampling_time_range=(6.,10.),
        rel_standing_envs=0.,rel_heading_envs=0.,heading_command=False,debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.,.07),lin_vel_y=(0.,.07),ang_vel_z=(0.,.07)))
    cfg.rewards.factory_load=RewardTermCfg(func=motor_load,weight=-1.)
    cfg.rewards.factory_progress.weight=12.
    cfg.rewards.factory_mean_drift=RewardTermCfg(func=drift,weight=-1.)
    cfg.rewards.mean_tracking=RewardTermCfg(func=mean_tracking,weight=9.)
    cfg.rewards.smooth_tracking=RewardTermCfg(func=instantaneous_tracking,weight=-4.)
    cfg.rewards.reverse_motion=RewardTermCfg(func=reverse_cost,weight=-3.)
    cfg.rewards.yaw_drift=None;cfg.episode_length_s=36.
    if MOTION_FOCUSED:
        # Action smoothness does not by itself bound closed-loop body ripple.
        # Progress remains strong enough that standing is not rewarded as smooth.
        cfg.rewards.factory_ripple.weight=-4.
        cfg.rewards.smooth_tracking.weight=-12.
        cfg.rewards.factory_mean_drift.weight=-2.
        cfg.rewards.factory_progress.weight=18.
    cfg.rewards.factory_progress.weight=30.
    cfg.rewards.factory_load.weight=-1.
    return cfg


def train_phase_rl(env,a,opts):
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab.utils.io import dump_yaml
    # Existing push implementation: 30N per planar component and3Nm,120ms.
    import s10_disturbance
    from robust_phase_rl import combined_push
    s10_disturbance.apply_push=combined_push
    sys.path.insert(0,str(ROOT/'rl_training/scripts/reinforcement_learning/rsl_rl'))
    import cli_args
    from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
    config=DeeproboticsS10RoughPPORunnerCfg();config.seed=a.seed;config.save_interval=50
    config.obs_groups={'actor':['policy','phase_state','torque_state'],'critic':['critic','phase_state','torque_state']}
    config.actor.update(class_name='joint_constraints_rl:SotaActor',baseline_path=a.baseline,source_path=a.checkpoint,obs_normalization=False)
    config.actor['distribution_cfg']['init_std']=.008;config.critic['hidden_dims']=[256,128,64]
    config.algorithm.learning_rate=1.e-5;config.algorithm.schedule='fixed';config.algorithm.entropy_coef=.00001
    cfg=cli_args.convert_rsl_rl_cfg_dict(config.to_dict());out=Path(a.output);dump_yaml(str(out/'agent.yaml'),cfg)
    env._factory_heat=PhysicsTorqueIntegral(env);env._factory_heat.enabled=True
    env._factory_heat_previous=torch.zeros_like(env._factory_heat.sum_squared)
    env._factory_heat_count=torch.zeros_like(env._factory_heat.count)
    reference=json.loads((ROOT/'results/round110_final_y/metrics.json').read_text())
    values=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in reference if r['tag']=='original'])
    budget=np.maximum(np.quantile(values,.9,axis=0),np.array([.5]*12+[.15]*4))
    names=[leg+'_'+joint+'_joint' for leg in ['fl','fr','hl','hr'] for joint in ['hipx','hipy','knee']]+[leg+'_wheel_joint' for leg in ['fl','fr','hl','hr']]
    env._continuation_motor_budget=torch.tensor([budget[names.index(name)] for name in env.scene['robot'].joint_names],device=env.device)
    env._joint_integral=torch.zeros(16,device=env.device)
    env._joint_error_ema=torch.zeros(16,device=env.device)
    env._joint_dual=torch.full((16,),.01,device=env.device);env._dual_active=False
    runner=OnPolicyRunner(RslRlVecEnvWrapper(env,clip_actions=100.),cfg,log_dir=a.output,device=env.device)
    term=env.command_manager.get_term('base_velocity')
    term._resample_command(torch.arange(env.num_envs,device=env.device))
    initial_commands=term.vel_command_b.clone()
    print('SOTA_COMMANDS_INITIAL',type(term).__name__,(initial_commands.abs()>.01).sum(0).tolist(),flush=True)
    parent=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    critic=torch.load(ROOT/'runs/round89_factory_phase_official_dt002/model_1079.pt',map_location=env.device,weights_only=False)
    runner.alg.critic.load_state_dict(critic['critic_state_dict'])
    source=parent['actor_state_dict'];current=runner.alg.actor.mlp.state_dict()
    err=max(float(((current[k][:,:v.shape[1]] if k=='0.weight' else current[k])-v.to(env.device)).abs().max())
        for k,v in {k.removeprefix('mlp.'):v for k,v in source.items() if k.startswith('mlp.')}.items())
    added=0.;assert err==0.,err
    metadata=parent_metadata()
    metadata.update(recovery_tilt_filter_tau_s='.5',recovery_filtered_trigger_tilt='.1',recovery_filtered_settle_tilt='.06',
        recovery_filter_lateral_only='0',recovery_trigger_tilt='.3',recovery_settle_tilt='.22',
        reset_on_phase_mode_change='1',yaw_phase_period_s=metadata.get('yaw_phase_period_s',metadata['phase_period_s']),
        internal_feature_dimension='84',input_dimension='589',velocity_history_frames='10',history_layout='9past57_then_current76')
    old_save=runner.alg.save
    def save():
        result=old_save();result.update(phase_conditioned=True,phase_reference=True,recovery_profile='filtered_all_phase_modes',
            forward_calibration=parent['forward_calibration'],eligibility_state_dict=parent['eligibility_state_dict'],
            deployment_metadata=metadata,tilt_guard=[.24,.30],sota_variant=VARIANT,internal_feature_dimension=84,history_velocity=True,velocity_error=True,adapter_start=None,lateral_controller_only=True,lateral_only_velocity_feedback=True,
            protected_low_state_dict=runner.alg.actor.protected_actor.state_dict(),factory_budget_reference=True,
            velocity_estimator_state_dict=runner.alg.actor.estimator.state_dict(),old_native_weights_frozen=False,joint_constraints=True,
            joint_dual_weights=env._joint_dual.clone(),joint_budget_robot_order=env._continuation_motor_budget.clone(),
            joint_names_robot_order=list(env.scene["robot"].joint_names),
            actor_parent_sha256=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),publication_hold=True,
            motion_focused=MOTION_FOCUSED,
            thermal_model_calibrated=False,temperature_observed=False)
        return result
    runner.alg.save=save
    initial=save();initial['iter']=0;torch.save(initial,out/'initial.pt')
    (out/'initialization.json').write_text(json.dumps({'variant':VARIANT,'source':a.checkpoint,
        'old_native_weights_max_error':err,'new_torque_columns_max_abs':added,'external_observation_dimension':589,
        'internal_feature_dimension':84,'temperature_model_calibrated':False,'motion_focused':MOTION_FOCUSED,'joint_budget_Nm_policy_order':budget.tolist(),'budget_reference':'original factory q90; floors0.5leg/0.15wheel'},indent=2))
    for parameter in runner.alg.actor.parameters():parameter.requires_grad_(False)
    for group in runner.alg.optimizer.param_groups:group['lr']=3.e-4
    runner.learn(a.critic_warmup,init_at_random_ep_len=True);runner.current_learning_iteration+=1
    env._dual_active=True
    for name,parameter in runner.alg.actor.named_parameters():parameter.requires_grad_(name.startswith('mlp.') or name.startswith('distribution.'))
    runner.alg.learning_rate=1.e-5
    for group in runner.alg.optimizer.param_groups:group['lr']=1.e-5
    pools=[]
    for folder in ['round82_raw_history','round84_mujoco_history']:
        directory=ROOT/'round113_training_evidence/datasets'/folder
        data=np.load(directory/'pool.npz');pools.append(torch.from_numpy(data['observation']).to(env.device))
    teacher=copy.deepcopy(runner.alg.actor.mlp).to(env.device).eval()
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    dimensions=torch.tensor([1.]*12+[5.]*4,device=env.device)
    parameters=list(runner.alg.actor.mlp.parameters());updates=0
    generator=torch.Generator(device=env.device);generator.manual_seed(a.seed+901)
    noise=torch.zeros(589,device=env.device);noise[513:516]=.005;noise[516:519]=.01
    noise[522:534]=.003;noise[538:554]=.01;noise[573:589]=.002
    physical=torch.tensor([.125,.25,.25]*4+[5.]*4,device=env.device)
    norm=torch.tensor([.08]*12+[1.2]*4,device=env.device)
    def preserve_and_regularize(optimizer,args,kwargs):
        nonlocal updates
        storage=runner.alg.storage
        raw=torch.cat([storage.observations[k] for k in ['policy','phase_state','torque_state']],-1)
        steps,robots=raw.shape[:2]
        with torch.enable_grad():
            offline=torch.cat([pool[torch.randint(len(pool),(256,),device=env.device)] for pool in pools])
            x=torch.zeros(512,76,device=env.device);x[:,:57]=offline
            x[:,57]=torch.rand(512,device=env.device);x[:,58]=1.
            x[:,59]=(torch.randn(512,device=env.device)*.15).clamp(-.5,.5)
            x[:,41:57]+=torch.randn(512,16,device=env.device)*.05
            flat=raw.flatten(0,1);online=flat[torch.randint(len(flat),(512,),device=env.device)]
            bc=torch.cat([repeat_history(x),online]);bc_current=bc[:,-76:]
            valid=(bc_current[:,3:5].norm(dim=-1)<.15)&(bc_current[:,:2].norm(dim=-1)*4.<2.)
            with torch.no_grad():target=teacher(runner.alg.actor.native_features(bc))
            difference=(runner.alg.actor.low_action(bc)-target).square()*dimensions
            bc_loss=(difference.mean(-1)*valid).sum()/valid.sum().clamp(min=1)
            spatial=bc_loss*0.;temporal=bc_loss*0.
            if VARIANT!='coverage':
                t=torch.randint(1,steps-1,(512,),device=env.device,generator=generator)
                r=torch.randint(robots,(512,),device=env.device,generator=generator)
                before=raw[t-1,r];middle=raw[t,r];after=raw[t+1,r]
                before_current=before[:,-76:];middle_current=middle[:,-76:];after_current=after[:,-76:]
                epsilon=(torch.rand((512,589),device=env.device,generator=generator)*2.-1.)*(noise>0.)
                amplitude=torch.minimum(.1*(after-middle).abs()+noise,4.*noise)
                probe=middle+amplitude*epsilon
                center_action=runner.alg.actor.raw_action(middle);probe_action=runner.alg.actor.raw_action(probe)
                sigma=runner.alg.actor.distribution.log_std_param.detach().exp().clamp(min=.008)
                # Analytic Gaussian KL avoids Monte-Carlo negativity/saturation.
                kl=.5*((center_action-probe_action)/sigma).square().mean(-1)
                low=1.e-4;high=1.e-2;nu=low/(high-low);lam=high*nu
                eta=(1.-lam/math.sqrt(low*high))*int((noise>0.).sum())
                weight=lam/(epsilon.abs().amax(-1).pow(eta)+nu)
                calm=(middle_current[:,3:5].norm(dim=-1)<.2)&(middle_current[:,58]>.8)
                values=weight*kl
                spatial=.05*(torch.logsumexp(torch.where(calm,values/.05,torch.full_like(values,-1.e8)),0)
                    -torch.log(calm.sum().clamp(min=1))) if bool(calm.any()) else bc_loss*0.
                a0=runner.alg.actor.raw_action(before);a2=runner.alg.actor.raw_action(after)
                curvature=(a2-2.*center_action+a0)*physical/norm
                displacement=(a2-a0)*physical/norm
                gain=torch.tanh(torch.linalg.vector_norm(1./(displacement.abs()+.1),dim=-1)).detach()
                errors=curvature.square().mean(-1)*gain
                same=(before_current[:,6:9]-middle_current[:,6:9]).abs().amax(-1)<1.e-5
                same&=(after_current[:,6:9]-middle_current[:,6:9]).abs().amax(-1)<1.e-5
                mask=calm&same&(~storage.dones[t-1,r,0].bool())&(~storage.dones[t,r,0].bool())
                temporal=(errors*mask).sum()/mask.sum().clamp(min=1)
            loss=5.*bc_loss+spatial+.02*temporal
            grads=torch.autograd.grad(loss,parameters)
        for parameter,gradient in zip(parameters,grads):
            if parameter.grad is None:parameter.grad=gradient
            else:parameter.grad.add_(gradient)
        torch.nn.utils.clip_grad_norm_(list(runner.alg.actor.parameters())+list(runner.alg.critic.parameters()),1.)
        updates+=1
        if updates%100==0:print('SOTA_REG',VARIANT,updates,'bc',float(bc_loss),'spatial',float(spatial),'temporal',float(temporal),flush=True)
    handle=runner.alg.optimizer.register_step_pre_hook(preserve_and_regularize)
    runner.learn(a.iterations,init_at_random_ep_len=True);handle.remove()
    observed=runner.alg.storage.observations['policy'][:,:,-51:-48]
    coverage={'axis_nonzero_samples':(observed.abs()>.01).sum((0,1)).tolist(),
        'standing_samples':int((observed.abs().amax(-1)<.01).sum()),
        'phase_blend_max':float(runner.alg.storage.observations['phase_state'][:,:,1].max())}
    (out/'command_coverage.json').write_text(json.dumps(coverage,indent=2));print('SOTA_COMMAND_COVERAGE',coverage,flush=True)
