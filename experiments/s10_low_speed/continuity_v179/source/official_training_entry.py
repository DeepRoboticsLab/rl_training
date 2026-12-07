"""PPO refinement on the exact independently verified MuJoCo motor backend."""
from pathlib import Path
from types import SimpleNamespace
import sys,argparse,json,copy,hashlib,time
import torch,numpy as np,yaml
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'round149'),str(ROOT/'round135'),str(ROOT/'round128'),str(ROOT/'round127'),str(ROOT/'round126'),str(ROOT/'round116'),str(ROOT/'round114'),str(ROOT/'round60'),str(ROOT)]
from rsl_rl.models import MLPModel
from rsl_rl.modules import GaussianDistribution
from normalized_policy import GoalPolicy,NormalizedGoalLow91 as GoalLow89
from continuous_policy import SmoothLow
from velocity_model import VelocityEstimator
from support_estimator import ReferenceEligibilityEstimator
from s10_policy import load_baseline,CalibratedPolicy
from official_env import OfficialEnv as MujocoEnv
from extended_low import ExtendedLow


class ConditionalGaussianDistribution(GaussianDistribution):
    def std_for(self,full):
        demand=full[:,520:522].clamp(min=0.).amax(-1,keepdim=True)
        mix=((demand-.05)/.01).clamp(0.,1.);mix=mix*mix*(3.-2.*mix)
        low=torch.tensor([.005]*12+[.0025]*4,device=full.device)
        return low+(self.log_std_param.exp()-low)*mix
    def update(self,mlp_output):
        self._distribution=torch.distributions.Normal(mlp_output,self.std_for(self.context))


class NativeRsl(MLPModel):
    def _get_latent_dim(self):return 91
    def __init__(self,*args,baseline_path,source_path,**kwargs):
        super().__init__(*args,**kwargs)
        cp=torch.load(source_path,map_location='cpu',weights_only=False);core=torch.load(ROOT/'runs/round120_selected/candidate.pt',map_location='cpu',weights_only=False)
        copied={k.removeprefix('mlp.'):v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')};current=self.mlp.state_dict()
        for key,value in copied.items():
            if key=='0.weight':current[key].zero_();current[key][:,:value.shape[1]]=value
            else:current[key].copy_(value)
        self.mlp.load_state_dict(current)
        old=SmoothLow(True,True);old.load_state_dict({k:v for k,v in core['actor_state_dict'].items() if k.startswith('mlp.')})
        estimator=VelocityEstimator(10);estimator.load_state_dict(core['velocity_estimator_state_dict'])
        eligibility=ReferenceEligibilityEstimator();eligibility.load_state_dict(core['eligibility_state_dict'])
        factory=load_baseline(baseline_path);cal=core['forward_calibration'];forward=CalibratedPolicy(factory,cal['best_commands'],cal['action_parameters'])
        for module in [old,estimator,eligibility,factory,forward]:
            for parameter in module.parameters():parameter.requires_grad_(False)
        new=GoalLow89();new.mlp=self.mlp
        self.policy=GoalPolicy(SimpleNamespace(original=factory,low=old,estimator=estimator,eligibility=eligibility,forward_actor=forward),new)
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        latent=MLPModel.get_latent(self,obs,masks,hidden_state)
        self.distribution.context=latent
        output=self.policy(latent)
        if stochastic_output:self.distribution.update(output);return self.distribution.sample()
        return output


sys.modules['s10_actor_round172']=sys.modules[__name__]

def main():
    from rsl_rl.runners import OnPolicyRunner
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--initial_actor_lr',type=float,default=1.e-4);p.add_argument('--num_envs',type=int,default=128);p.add_argument('--iterations',type=int,default=1000);p.add_argument('--warmup',type=int,default=80);p.add_argument('--max_speed',type=float,default=.15);p.add_argument('--seed',type=int,default=135701);p.add_argument('--source',default='runs/round129_seam_native/model_200.pt');p.add_argument('--output',default='runs/round135_mujoco_native');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    if a.smoke:a.num_envs=min(a.num_envs,32);a.warmup=0;a.iterations=10
    source=ROOT/a.source;out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    env=MujocoEnv(a.num_envs,'cuda:0',a.seed,a.max_speed,threads=12)
    cfg=yaml.safe_load((ROOT/'runs/round133_tracking_native/agent.yaml').read_text())
    cfg['seed']=a.seed;cfg['obs_groups']={'actor':['policy'],'critic':['critic']};cfg['save_interval']=50
    cfg['actor'].update(class_name='s10_actor_round172:NativeRsl',source_path=str(source),baseline_path=str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'))
    cfg['actor']['distribution_cfg'].update(class_name='s10_actor_round172:ConditionalGaussianDistribution',init_std=.06)
    cfg['num_steps_per_env']=96
    cfg['algorithm'].update(learning_rate=3.e-5,schedule='fixed',entropy_coef=0.,gamma=.997,lam=.99,use_clipped_value_loss=False)
    (out/'agent.yaml').write_text(yaml.safe_dump(cfg));(out/'env.json').write_text(json.dumps(env.cfg,indent=2))
    runner=OnPolicyRunner(env,cfg,log_dir=str(out),device='cuda:0')
    critic_donor=torch.load(ROOT/'runs/round142_mean_native/model_1550.pt',map_location='cuda:0',weights_only=False)
    runner.alg.critic.load_state_dict(critic_donor['critic_state_dict'])
    actor_parameters=[p for p in runner.alg.actor.parameters() if p.requires_grad]
    runner.alg.optimizer=torch.optim.Adam([{'params':actor_parameters,'lr':3.e-5},{'params':list(runner.alg.critic.parameters()),'lr':3.e-4}])
    parent=torch.load(ROOT/'runs/round120_selected/candidate.pt',map_location='cpu',weights_only=False)
    actual_meta=json.loads((ROOT/'round164/clock_metadata.json').read_text());actual_meta.update(input_dimension='589',history_layout='9past57_then_current76_cadence_v3',runtime_contract='s10_continuous_cadence_v3',filter_blend_version='2',internal_feature_dimension='91',progressive_goal_conditioning='1',native_extension_end='.06',new_native_yaw_velocity_feedback='1',unpublished_continuation=out.name,official_terrain_refinement='1')
    trust={'accepted':0,'rejected':0,'actor_lr':a.initial_actor_lr,'phase':'goal_columns_only','max_accepted_mean_kl':0.,'max_accepted_p95_kl':0.}
    old_save=runner.alg.save
    def save():
        cp=old_save();cp.update(forward_calibration=parent['forward_calibration'],eligibility_state_dict=parent['eligibility_state_dict'],velocity_estimator_state_dict=runner.alg.actor.policy.estimator.state_dict(),deployment_metadata=actual_meta,old_native_weights_frozen=True,high_native_weights_finetuned=True,internal_feature_dimension=91,new_native_yaw_velocity_feedback=True,aligned_native_extension=True,publication_hold=True,temperature_observed=False,source_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),backend_verified=False,official_terrain_training=True)
        cp.update(trust_region_state=dict(trust),curriculum_state={'fraction':env.curriculum_fraction,'common_step_counter':env.common_step_counter})
        return cp
    runner.alg.save=save
    with torch.no_grad():runner.alg.actor.distribution.log_std_param.copy_(torch.tensor([.01]*12+[.005]*4,device=env.device).log())
    if a.resume:
        saved=torch.load(source,map_location='cpu',weights_only=False)
        runner.load(str(source),map_location=env.device)
        trust.update(saved['trust_region_state']);trust['actor_lr']=min(trust['actor_lr'],1.e-6)
        trust['phase']='all_layers_small_steps';trust['last_env_falls']=0
        trust['actor_lr']=3.e-6;trust['exploration_origin']=trust['accepted']
        with torch.no_grad():runner.alg.actor.distribution.log_std_param.copy_(torch.tensor([.06]*12+[.03]*4,device=env.device).log())
        continuing_exploration='exploration_origin' in saved['trust_region_state']
        trust.setdefault('exploration_origin',trust['accepted'])
        trust.setdefault('cadence_origin',trust['accepted'])
        cadence_fraction=float(saved.get('deployment_metadata',{}).get('cadence_fraction','0'))
        env.clock.metadata['cadence_fraction']=str(cadence_fraction);actual_meta['cadence_fraction']=str(cadence_fraction)
        if not continuing_exploration:
            trust['actor_lr']=1.e-6
            with torch.no_grad():runner.alg.actor.distribution.log_std_param.copy_(torch.tensor([.06]*12+[.03]*4,device=env.device).log())
        env.common_step_counter=saved['curriculum_state']['common_step_counter']
        env.curriculum_fraction=min(saved['curriculum_state']['fraction'],.20)
        for i in range(env.num_envs):env._sample_target(i)
        env._build(np.ones(env.num_envs,dtype=bool))
        print('RESUMED_ADAPTATION',trust,'curriculum',env.curriculum_fraction,flush=True)
    if a.warmup>0:
        for parameter in runner.alg.actor.parameters():parameter.requires_grad_(False)
        for group in runner.alg.optimizer.param_groups:group['lr']=3.e-4
        runner.learn(a.warmup,init_at_random_ep_len=False)
    runner.current_learning_iteration+=1
    for name,parameter in runner.alg.actor.named_parameters():parameter.requires_grad_(name.startswith('mlp.') or name.startswith('distribution.'))
    runner.alg.learning_rate=3.e-5
    for group in runner.alg.optimizer.param_groups:group['lr']=3.e-5
    core_error=max(float((runner.alg.actor.policy.low.state_dict()[k].cpu()-v).abs().max()) for k,v in parent['actor_state_dict'].items() if k.startswith('mlp.'))
    assert core_error==0.,core_error
    (out/'initialization.json').write_text(json.dumps({'source':str(source),'protected_v120_core_weight_max_error':core_error,'backend_description':env.cfg,'actor_privileged_inputs':False},indent=2))
    from tensordict import TensorDict
    env.curriculum_origin=env.common_step_counter
    actor=runner.alg.actor;parameters=list(actor.mlp.parameters());first=actor.mlp[0].weight
    sys.path.insert(0,str(ROOT/'round137'))
    from factory_continuous import FactoryContinuous
    cal=parent['forward_calibration']
    teacher_forward=CalibratedPolicy(actor.policy.original,cal['best_commands'],cal['action_parameters'])
    teacher=FactoryContinuous(SimpleNamespace(original=actor.policy.original,low=actor.policy.low,estimator=actor.policy.estimator,eligibility=actor.policy.eligibility,forward_actor=teacher_forward)).to(env.device).eval()
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    reference_teacher=torch.jit.load(str(ROOT/'artifacts/round155_goal450/policy_jit.pt'),map_location=env.device).eval()
    for parameter in reference_teacher.parameters():parameter.requires_grad_(False)
    actual_meta['counterfactual_high_y_teacher']='factory_continuous_012_to_030'
    actual_meta.update(normalized_actual_goal_channels='2',balanced_MLP_optimizer='1',yaw_teacher_anchor_weight='20',spatial_goal_y_cap_begin='.14',spatial_goal_y_cap_end='.16',spatial_goal_yaw_cap_begin='.19',spatial_goal_yaw_cap_end='.21')
    actual_meta['training_high_y_sampling_fraction']='.40'
    actual_meta.update(low_y_teacher_anchor_weight='20',teacher_wheel_weight='2',teacher_leg_weights='1,2,2')
    actual_meta['training_exploration']='conditional_low005_high060_annealed_to030'
    actual_meta['deployment_actions']='deterministic_mean'

    inherited_columns=first[:,:84].detach().clone()
    def goal_column_mask(gradient):
        if trust['accepted']<200:
            gradient=gradient.clone();gradient[:,:84]=0.
        return gradient
    mask_hook=first.register_hook(goal_column_mask)
    def stabilize(optimizer,args,kwargs):
        optimizer.param_groups[0]['lr']=trust['actor_lr'];optimizer.param_groups[1]['lr']=3.e-4
        runner.alg.learning_rate=trust['actor_lr']
    hook=runner.alg.optimizer.register_step_pre_hook(stabilize)
    old_update=runner.alg.update
    def bounded_update():
        all_layers=trust['accepted']>=200
        phase='all_layers_small_steps' if all_layers else 'goal_columns_only'
        if trust['phase']!=phase:
            trust['phase']=phase;trust['actor_lr']=1.e-6
            print('TRUST_PHASE',phase,flush=True)
        for name,parameter in actor.named_parameters():
            parameter.requires_grad_(name.startswith('mlp.') and (all_layers or name=='mlp.0.weight'))
        raw=runner.alg.storage.observations['policy'].flatten(0,1)
        eligible=(raw[:,520:522].clamp(min=0.).amax(-1)>.0501).nonzero().flatten()
        if len(eligible)==0:eligible=torch.arange(len(raw),device=env.device)
        chosen=eligible[torch.randint(len(eligible),(min(1024,len(eligible)),),device=env.device)]
        batch=TensorDict({'policy':raw[chosen].clone()},batch_size=[len(chosen)],device=env.device)
        before_weights=[p.detach().clone() for p in parameters]
        optimizer_states=[copy.deepcopy(runner.alg.optimizer.state.get(p,{})) for p in parameters]
        with torch.inference_mode():
            before=actor(batch).clone();sigma=actor.distribution.std_for(batch['policy']).clone()
        losses=old_update()
        reference=raw[chosen];base_valid=(reference[:,571]>.85)&(reference[:,516:518].norm(dim=-1)<.22)
        scale=torch.tensor([1.,2.,2.]*4+[2.]*4,device=env.device);anchors=[]
        y_examples=reference[base_valid&(reference[:,520]>.0501)].detach().clone()
        if len(y_examples)>=32:
            y_examples[:,519:522]=0.;y_examples[:,520]=torch.empty(len(y_examples),device=env.device).uniform_(.12,.30)
            with torch.no_grad():y_target=teacher(y_examples)
            anchors.append((TensorDict({'policy':y_examples},batch_size=[len(y_examples)],device=env.device),y_target,1.))
        low_examples=reference[base_valid&(reference[:,520]>.0501)&(reference[:,520]<.10)&(reference[:,521].abs()<.001)].detach().clone()
        if len(low_examples)>=16:
            with torch.no_grad():low_target=reference_teacher(low_examples)
            anchors.append((TensorDict({'policy':low_examples},batch_size=[len(low_examples)],device=env.device),low_target,20.))
        yaw_examples=reference[base_valid&(reference[:,521]>.0501)&(reference[:,520].abs()<.001)].detach().clone()
        if len(yaw_examples)>=16:
            yaw_examples[:len(yaw_examples)//2,521]=torch.empty(len(yaw_examples)//2,device=env.device).uniform_(.12,.30)
            with torch.no_grad():yaw_target=reference_teacher(yaw_examples)
            anchors.append((TensorDict({'policy':yaw_examples},batch_size=[len(yaw_examples)],device=env.device),yaw_target,20.))
        def anchor_loss():return sum(weight*(((actor(examples)-target)*scale).square()).mean() for examples,target,weight in anchors)
        bc_before=None;bc_after=None
        if anchors:
            bc=anchor_loss();bc_before=float(bc.detach());runner.alg.optimizer.zero_grad();bc.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.);runner.alg.optimizer.step()
            with torch.no_grad():bc_after=float(anchor_loss())
        losses['teacher_anchor_mse']=0. if bc_after is None else bc_after
        trust['last_teacher_mse_before']=bc_before;trust['last_teacher_mse_after']=bc_after
        with torch.inference_mode():
            after=actor(batch);kl=.5*((after-before)/sigma).square().sum(-1)
            mean=float(kl.mean());p95=float(torch.quantile(kl,.95))
        accepted=bool(torch.isfinite(kl).all()) and mean<=.02 and p95<=.10
        if not accepted:
            with torch.no_grad():
                for parameter,previous,state in zip(parameters,before_weights,optimizer_states):
                    parameter.copy_(previous);runner.alg.optimizer.state[parameter]=state
            trust['rejected']+=1;trust['actor_lr']=max(1.e-8,trust['actor_lr']*.5)
        else:
            trust['accepted']+=1
            trust['max_accepted_mean_kl']=max(trust['max_accepted_mean_kl'],mean)
            trust['max_accepted_p95_kl']=max(trust['max_accepted_p95_kl'],p95)
            if not all_layers:assert float((first[:,:84]-inherited_columns).abs().max())==0.
            if mean<.005 and p95<.03:trust['actor_lr']=min(3.e-6 if all_layers else 1.e-4,trust['actor_lr']*1.05)
            elif mean>.015:trust['actor_lr']*=.9
            with torch.inference_mode():
                command=env.commands;axis=command.abs().argmax(-1);index=torch.arange(env.num_envs,device=env.device)
                magnitude=command[index,axis];fraction=env.curriculum_fraction
                maximum=.065+(env.max_speed-.065)*fraction*fraction*(3.-2.*fraction)
                now=torch.as_tensor(env.backend.raw[:,79].copy(),device=env.device)
                age=now-torch.as_tensor(env.last_command_time,device=env.device)
                valid=(magnitude>.0501)&(magnitude>=maximum*.75)&(magnitude<=maximum+.0001)&(now>=10.)&(age>=4.)
                errors={};counts={}
                for tested_axis,label in [(1,'y_m_s'),(2,'yaw_rad_s')]:
                    selected=valid&(axis==tested_axis);counts[label]=int(selected.sum())
                    errors[label]=float((env.mean_velocity[index,axis]-magnitude).abs()[selected].mean()) if counts[label] else None
            new_falls=env.falls-trust.get('last_env_falls',env.falls)
            passed=counts['y_m_s']>=4 and counts['yaw_rad_s']>=4 and errors['y_m_s']<=max(.015,.20*maximum) and errors['yaw_rad_s']<=max(.02,.20*maximum) and new_falls==0
            if passed:env.curriculum_fraction=min(env.curriculum_fraction+1./1200.,1.)
            trust['curriculum_tracking_error']=errors;trust['curriculum_gate_passed']=passed
            trust['last_env_falls']=env.falls;trust['column_step_multipliers']=[1.,1.,1.]
            with torch.no_grad():
                cap=torch.tensor([.06]*12+[.03]*4,device=env.device)*(0.5**min((trust['accepted']-trust['exploration_origin'])/1000.,1.))
                actor.distribution.log_std_param.copy_(torch.minimum(actor.distribution.log_std_param,cap.log()))
        if accepted:
            cadence_fraction=min(max((trust['accepted']-trust['cadence_origin'])/600.,0.),1.)
            env.clock.metadata['cadence_fraction']=str(cadence_fraction);actual_meta['cadence_fraction']=str(cadence_fraction)
            trust['cadence_fraction']=cadence_fraction
        losses['policy_kl']=mean;losses['accepted_actor_update']=float(accepted)
        if not accepted or trust['accepted']<=3 or trust['accepted']%25==0:
            print('BOUNDED_POLICY_UPDATE',trust,'kl_mean',mean,'kl_p95',p95,'curriculum',env.curriculum_fraction,'falls',env.falls,flush=True)
        return losses
    runner.alg.update=bounded_update
    try:runner.learn(a.iterations,init_at_random_ep_len=False)
    finally:hook.remove();mask_hook.remove();env.close()
    print('MUJOCO_NATIVE_TRAIN_COMPLETE',a.iterations,flush=True)


if __name__=='__main__':main()
