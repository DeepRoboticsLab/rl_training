"""Isaac Lab physics with the same deployed SDK589 actor packet and critic-only GT."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch,json,sys
from tensordict import TensorDict
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'round164'))
from cadence_clock import ContinuousClockTorch
ACTIVE=None

class OfficialEnv:
    def __init__(self,n=512,device='cuda:0',seed=172701,max_speed=.3,threads=12):
        assert ACTIVE is not None and ACTIVE.num_envs==n
        self.env=ACTIVE;self.num_envs=n;self.num_actions=16;self.device=torch.device(self.env.device);self.unwrapped=self
        self.max_episode_length=round(self.env.cfg.episode_length_s/self.env.step_dt);self.common_step_counter=0;self.curriculum_origin=None;self.curriculum_fraction=0.;self.max_speed=max_speed
        self.rng=np.random.default_rng(seed);self.targets=np.zeros((n,3),np.float32);self.last_command_time=np.zeros(n);self.next_change=np.zeros(n);self.mix=np.zeros((n,3),np.float32)
        self.episode_length_buf=torch.zeros(n,dtype=torch.long,device=self.device);self.mean_velocity=torch.zeros(n,3,device=self.device)
        self.history=torch.zeros(n,10,57,device=self.device);self.previous_actions=torch.zeros(n,16,device=self.device);self.return_sum=torch.zeros(n,device=self.device)
        self.falls=0;self.completed=0;self.backend=SimpleNamespace(raw=np.zeros((n,80)))
        self.metadata=json.loads((ROOT/'artifacts/round169_preserved2500/deployment_metadata.json').read_text())
        self.clock=ContinuousClockTorch(n,self.device,float(self.metadata['phase_period_s']),yaw_enabled=True,yaw_period=float(self.metadata['yaw_phase_period_s']),activation_time=4.,preserve_heading_on_recovery=True,metadata=self.metadata)
        self.robot=self.env.scene['robot'];self.joints=self.robot.find_joints(self.env.cfg.joint_names,preserve_order=True)[0];self.body=self.robot.find_bodies('base_link')[0]
        self.physical=torch.zeros(n,5,device=self.device);self.physical[:,0]=self.robot.root_physx_view.get_masses().sum(-1).to(self.device)
        self.cfg={'physics':'official Isaac Lab/PhysX S10','physics_dt':self.env.cfg.sim.dt,'policy_dt':self.env.step_dt,'num_envs':n,'seed':seed,'terrain':'official five rough terrain generators plus configured plane fraction','actor_input':'SDK57x10 plus measured phase/heading3 and torque16; no GT velocity or terrain','critic_physical_fields':['total_mass_kg','reserved0','reserved0','reserved0','reserved0'],'command_range':[0,.3],'mixed_axes_training':True,'high_speed_fraction':.40,'published_low005_core_frozen':True}
        self.env.reset();self._reset(np.ones(n,dtype=bool));self._build(np.ones(n,dtype=bool))
    def _sample_target(self,i):
        axis=1 if self.rng.random()<.65 else 2
        f=float(np.clip(self.curriculum_fraction,0.,1.));high=.065+(.3-.065)*f*f*(3.-2.*f)
        speed=float(self.rng.uniform(.05,high))
        if self.rng.random()<.40:speed=float(self.rng.uniform(.12,.3))
        if self.rng.random()<.10:speed=.05
        self.targets[i]=0.;self.targets[i,axis]=speed;self.mix[i]=0.
        if speed>.06 and self.rng.random()<.30:
            other=(1 if axis==2 else 2) if self.rng.random()<.8 else 0
            self.mix[i,other]=float(self.rng.uniform(.01,.025))
    def _reset(self,mask):
        for i in np.flatnonzero(mask):self._sample_target(i);self.last_command_time[i]=4.;self.next_change[i]=float(self.rng.uniform(18.,26.))
        m=torch.as_tensor(mask,device=self.device)
        self.episode_length_buf[m]=0;self.mean_velocity[m]=0.;self.previous_actions[m]=0.;self.return_sum[m]=0.
        for name in ['elapsed','cadence_excess','reference','settled','filtered_gravity','range_blend','range_velocity']:getattr(self.clock,name)[m]=0
        for name in ['active','last_yaw_mode','recovering','range_high']:getattr(self.clock,name)[m]=False
    def _commands(self):
        now=self.episode_length_buf.detach().cpu().numpy()*.02
        c=self.targets+self.mix*(.5-.5*np.cos(2.*np.pi*(now[:,None]-4.)/20.));c[now<4.]=0.
        return torch.from_numpy(c.astype(np.float32)).to(self.device)
    def _set_commands(self,command):
        term=self.env.command_manager.get_term('base_velocity');term.vel_command_b[:]=command;term.is_standing_env[:]=False;term.is_heading_env[:]=False;term.time_left[:]=1.e6
    def _build(self,reset_mask=None):
        self.commands=self._commands();self._set_commands(self.commands)
        obs=self.env.observation_manager.compute()['policy'].clone();obs[:,6:9]=self.commands
        assert obs.shape==(self.num_envs,57),obs.shape
        self.history=torch.roll(self.history,-1,1);self.history[:,-1]=obs
        if reset_mask is not None:
            m=torch.as_tensor(reset_mask,device=self.device);self.history[m]=obs[m,None,:]
        q=self.robot.data.root_quat_w;yaw=torch.atan2(2.*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1.-2.*(q[:,2].square()+q[:,3].square()))
        clock=self.clock.update(obs,yaw,self.episode_length_buf*.02)
        full=torch.cat([self.history.flatten(1),clock,self.robot.data.applied_torque[:,self.joints]/50.],-1)
        velocity=torch.cat([self.robot.data.root_lin_vel_b[:,:2],self.robot.data.root_ang_vel_b[:,2:3]],-1)
        critic=torch.cat([full,velocity/.1,self.mean_velocity/.1,self.physical,self.episode_length_buf[:,None]/self.max_episode_length],-1)
        assert full.shape==(self.num_envs,589) and critic.shape==(self.num_envs,601)
        self.observations=TensorDict({'policy':full,'critic':critic},batch_size=[self.num_envs],device=self.device)
        self.backend.raw[:,79]=self.episode_length_buf.detach().cpu().numpy()*.02
    def get_observations(self):return self.observations
    def step(self,actions):
        commands=self.commands.clone();self._set_commands(commands);now=self.episode_length_buf*.02
        force=torch.zeros(self.num_envs,1,3,device=self.device);torque=torch.zeros_like(force)
        push=((now%20.)>=10.)&((now%20.)<10.12)
        sign=torch.where(torch.arange(self.num_envs,device=self.device)%2==0,1.,-1.)
        force[:,0,1]=push*sign*30.;torque[:,0,2]=push*sign*3.
        self.robot.set_external_force_and_torque(force,torque,body_ids=self.body,is_global=True)
        _,_,terminated,truncated,_=self.env.step(actions)
        velocity=torch.cat([self.robot.data.root_lin_vel_b[:,:2],self.robot.data.root_ang_vel_b[:,2:3]],-1)
        self.mean_velocity+=.02/(1.44+.02)*(velocity-self.mean_velocity)
        axis=commands.abs().argmax(-1);index=torch.arange(self.num_envs,device=self.device);target=commands[index,axis]
        scale=torch.full_like(commands,.015);scale[:,2]=.025;scale[index,axis]=torch.where(axis==2,.08,.05)
        error=(self.mean_velocity-commands)/scale;components=torch.sqrt(1.+error.square())-1.
        weights=torch.full_like(commands,24.);weights[index,axis]=36.
        progress=(self.mean_velocity[index,axis]/target.clamp(min=.025)).clamp(-2.,1.)
        instant=(torch.sqrt(1.+((velocity-commands)/torch.tensor([.05,.05,.08],device=self.device)).square())-1.).sum(-1)
        ripple=((velocity-self.mean_velocity)/torch.tensor([.1,.1,.2],device=self.device)).square().sum(-1).clamp(max=30.)
        gravity=self.robot.data.projected_gravity_b;gyro=self.robot.data.root_ang_vel_b
        torque_nm=self.robot.data.applied_torque[:,self.joints];energy=torque_nm.square().sum(-1)/300.
        physical_scale=torch.tensor([.125,.25,.25]*4+[5.]*4,device=self.device)
        rate=(((actions-self.previous_actions)*physical_scale/torch.tensor([.04]*12+[.8]*4,device=self.device)).square().mean(-1)).clamp(max=100.)
        reward=(50.*progress-(components*weights).sum(-1)-.5*instant-.1*ripple-3.*gravity[:,:2].square().sum(-1)-.02*gyro[:,:2].square().sum(-1)-.02*energy-.05*rate)*.02
        reward=torch.where((now>=6.)&(target>.01),reward,0.)
        finite=torch.isfinite(velocity).all(-1)&torch.isfinite(actions).all(-1)
        bad=terminated|~finite;reward=torch.nan_to_num(reward,nan=-500.)-bad*500.;done=bad|truncated
        self.previous_actions=actions.clone();self.episode_length_buf+=1;self.return_sum+=reward;self.falls+=int(bad.sum());extras={'time_outs':truncated.float()}
        if bool(done.any()):
            extras['episode']={'reward':self.return_sum[done].mean(),'fall_fraction':bad[done].float().mean(),'fall_total':float(self.falls),'requested_axis_error':(velocity[index,axis]-target).abs()[done].mean()};self.completed+=int(done.sum())
        times=self.episode_length_buf.detach().cpu().numpy()*.02
        for i in np.flatnonzero(times>=self.next_change):self._sample_target(i);self.last_command_time[i]=times[i];self.next_change[i]=times[i]+float(self.rng.uniform(18.,26.))
        mask=done.detach().cpu().numpy()
        if mask.any():self._reset(mask)
        self._build(mask if mask.any() else None);self.common_step_counter+=1
        return self.observations,reward,done.long(),extras
    def close(self):pass
