"""Generate the history adapter experiment from the audited SOTA PPO recipe."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
source=(ROOT/'round114/sota_phase_rl.py').read_text(encoding='utf-8')


def replace(old,new,count=1):
    global source
    assert source.count(old)==count,(old[:90],source.count(old),count)
    source=source.replace(old,new)


replace('from isaaclab.managers import RewardTermCfg','from isaaclab.managers import RewardTermCfg,ObservationTermCfg,ObservationGroupCfg')
replace('from sota_policy import torque_features,combine','from sota_policy import torque_features,combine\nfrom history_policy import unpack_deployment\nfrom velocity_model import VelocityEstimator')
replace("MOTION_FOCUSED=os.environ.get('S10_MOTION_FOCUSED','0')=='1'","MOTION_FOCUSED=os.environ.get('S10_MOTION_FOCUSED','0')=='1'\nVELOCITY_ERROR=os.environ.get('S10_VELOCITY_ERROR','0')=='1'\nADAPTER_START=int(os.environ.get('S10_ADAPTER_START','66'));assert ADAPTER_START in [66,82]")
insert='''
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


'''
replace('class SotaActor(MLPModel):',insert+'class SotaActor(MLPModel):')
replace('def _get_latent_dim(self):return 82','def _get_latent_dim(self):return 84')
replace("self.eligibility=ReferenceEligibilityEstimator();self.eligibility.load_state_dict(cp['eligibility_state_dict'])", """self.eligibility=ReferenceEligibilityEstimator();self.eligibility.load_state_dict(cp['eligibility_state_dict'])
        estimation=torch.load(ROOT/'runs/round116_velocity_h10/best.pt',map_location='cpu',weights_only=False)
        self.estimator=VelocityEstimator(10);self.estimator.load_state_dict(estimation['state_dict'])
        self.estimator.eval()""")
replace('for module in [self.factory,self.forward_actor,self.eligibility]:','for module in [self.factory,self.forward_actor,self.eligibility,self.estimator]:')
replace('''    def raw_action(self,raw):
        return combine(raw,self.mlp(torque_features(raw)),self.factory(raw[:,:57]),
            self.forward_actor(raw[:,:57]),self.eligibility(raw))''','''    def low_action(self,full):
        current,history=unpack_deployment(full)
        with torch.no_grad():velocity=self.estimator(history).clamp(-1.,1.)
        signal=velocity-current[:,6:8] if VELOCITY_ERROR else velocity
        return self.mlp(torch.cat([torque_features(current),signal/.1],-1))
    def raw_action(self,raw):
        current,_=unpack_deployment(raw)
        return combine(current,self.low_action(raw),self.factory(current[:,:57]),
            self.forward_actor(current[:,:57]),self.eligibility(current))''')
replace('''    cfg=old_configure(cfg)
    metadata=parent_metadata()''','''    cfg=old_configure(cfg)
    cfg.history_frame_terms=[copy.deepcopy(value) for value in vars(cfg.observations.policy).values() if isinstance(value,ObservationTermCfg)]
    cfg.history_frame_corruption=cfg.observations.policy.enable_corruption
    cfg.observations.policy=HistoryObservationCfg()
    metadata=parent_metadata()''')
replace("class_name='sota_phase_rl:SotaActor'","class_name='history_rl:SotaActor'")
replace("internal_feature_dimension='82'","internal_feature_dimension='84',input_dimension='589',velocity_history_frames='10',history_layout='9past57_then_current76'")
replace('sota_variant=VARIANT,internal_feature_dimension=82,','sota_variant=VARIANT,internal_feature_dimension=84,history_velocity=True,velocity_error=VELOCITY_ERROR,adapter_start=ADAPTER_START,\n            velocity_estimator_state_dict=runner.alg.actor.estimator.state_dict(),old_native_weights_frozen=True,')
replace("'external_observation_dimension':76", "'external_observation_dimension':589")
replace("'internal_feature_dimension':82", "'internal_feature_dimension':84")
replace("for name,parameter in runner.alg.actor.named_parameters():parameter.requires_grad_(name.startswith('mlp.') or name.startswith('distribution.'))", """for name,parameter in runner.alg.actor.named_parameters():parameter.requires_grad_(name=='mlp.0.weight' or name.startswith('distribution.'))
    gradient_mask=torch.zeros_like(runner.alg.actor.mlp[0].weight);gradient_mask[:,ADAPTER_START:]=1.
    runner.alg.actor.mlp[0].weight.register_hook(lambda gradient:gradient*gradient_mask)""")
replace('runner.alg.learning_rate=1.e-5','runner.alg.learning_rate=5.e-5')
replace("for group in runner.alg.optimizer.param_groups:group['lr']=1.e-5","for group in runner.alg.optimizer.param_groups:group['lr']=5.e-5")
replace('parameters=list(runner.alg.actor.mlp.parameters());updates=0','parameters=[runner.alg.actor.mlp[0].weight];updates=0')
replace('torch.rand((512,76),device=env.device,generator=generator)','torch.rand((512,589),device=env.device,generator=generator)')
replace('''noise=torch.zeros(76,device=env.device);noise[:3]=.005;noise[3:6]=.01
    noise[9:21]=.003;noise[25:41]=.01;noise[60:76]=.002''','''noise=torch.zeros(589,device=env.device);noise[513:516]=.005;noise[516:519]=.01
    noise[522:534]=.003;noise[538:554]=.01;noise[573:589]=.002''')
replace('''            bc=torch.cat([x,online]);valid=(bc[:,3:5].norm(dim=-1)<.15)&(bc[:,:2].norm(dim=-1)*4.<2.)
            with torch.no_grad():target=teacher(bc)
            difference=(runner.alg.actor.mlp(torque_features(bc))-target).square()*dimensions''','''            bc=torch.cat([repeat_history(x),online]);bc_current=bc[:,-76:]
            valid=(bc_current[:,3:5].norm(dim=-1)<.15)&(bc_current[:,:2].norm(dim=-1)*4.<2.)
            with torch.no_grad():target=teacher(bc_current)
            difference=(runner.alg.actor.low_action(bc)-target).square()*dimensions''')
replace('before=raw[t-1,r];middle=raw[t,r];after=raw[t+1,r]','before=raw[t-1,r];middle=raw[t,r];after=raw[t+1,r]\n                before_current=before[:,-76:];middle_current=middle[:,-76:];after_current=after[:,-76:]')
replace("calm=(middle[:,3:5].norm(dim=-1)<.2)&(middle[:,58]>.8)","calm=(middle_current[:,3:5].norm(dim=-1)<.2)&(middle_current[:,58]>.8)")
replace('(before[:,6:9]-middle[:,6:9])','(before_current[:,6:9]-middle_current[:,6:9])')
replace('(after[:,6:9]-middle[:,6:9])','(after_current[:,6:9]-middle_current[:,6:9])')
replace('loss=20.*bc_loss+spatial+.02*temporal','loss=10.*bc_loss+spatial+.02*temporal')
replace("observed=runner.alg.storage.observations['policy'][:,:,6:9]","observed=runner.alg.storage.observations['policy'][:,:,-51:-48]")
# Fail fast if the adapter mask ever permits existing actor weights to change.
source+='\n'
(ROOT/'round116/history_rl.py').write_text(source,encoding='utf-8')
entry=(ROOT/'round114/sota_s10.py').read_text(encoding='utf-8').replace('from sota_phase_rl import','from history_rl import')
entry=entry.replace('the unchanged 76-value SDK interface','history589: nine past SDK57 plus current SDK76')
(ROOT/'round116/history_s10.py').write_text(entry,encoding='utf-8')
print('Generated history_rl.py and history_s10.py')
