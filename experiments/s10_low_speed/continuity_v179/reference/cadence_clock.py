"""Vectorized SDK clock using only measured IMU and SI commands."""
import torch


class ContinuousClockTorch:
    def __init__(self,n,device,period,dt=.02,yaw_enabled=False,recovery=None,activation_time=3.,yaw_period=None,reset_on_mode_change=False,preserve_heading_on_recovery=False,metadata=None):
        self.period=period;self.dt=dt;self.yaw_enabled=yaw_enabled;self.recovery=recovery
        self.yaw_period=period if yaw_period is None else yaw_period
        self.reset_on_mode_change=reset_on_mode_change
        self.preserve_heading_on_recovery=preserve_heading_on_recovery
        self.activation_time=activation_time
        self.elapsed=torch.zeros(n,device=device,dtype=torch.float64)
        self.cadence_excess=torch.zeros(n,device=device,dtype=torch.float64)
        self.periods=torch.as_tensor(period,device=device,dtype=torch.float64).expand(n)
        self.yaw_periods=torch.as_tensor(self.yaw_period,device=device,dtype=torch.float64).expand(n)
        if yaw_period is not None:
            self.reset_on_mode_change|=bool(torch.any(torch.abs(self.yaw_periods-self.periods)>1e-8))
        self.reference=torch.zeros_like(self.elapsed)
        self.active=torch.zeros(n,device=device,dtype=torch.bool)
        self.last_yaw_mode=torch.zeros_like(self.active)
        self.recovering=torch.zeros_like(self.active)
        self.settled=torch.zeros(n,device=device,dtype=torch.long)
        self.filtered_gravity=torch.zeros(n,2,device=device,dtype=torch.float64)
        self.metadata=metadata or {}
        assert self.metadata.get('continuous_mixed_clock')=='1'
        assert abs(float(self.yaw_period)-float(self.period))<1.e-6
        self.minimum=float(self.metadata['phase_command_min']);self.maximum=float(self.metadata['phase_command_max']);self.other=float(self.metadata['phase_other_command_max'])
        self.transition=float(self.metadata.get('phase_transition_s','2'))
        self.range_blend=torch.zeros_like(self.elapsed);self.range_velocity=torch.zeros_like(self.elapsed);self.range_high=torch.zeros_like(self.active)
        self.range_omega=float(self.metadata['range_transition_omega'])
        self.range_y_on=float(self.metadata['range_y_on']);self.range_y_off=float(self.metadata['range_y_off'])
        self.range_yaw_on=float(self.metadata['range_yaw_on']);self.range_yaw_off=float(self.metadata['range_yaw_off'])
        self.lateral_filter=self.metadata.get('recovery_filter_lateral_only')=='1'
        self.recovery={k[len('recovery_'):]:float(v) for k,v in self.metadata.items() if k in ['recovery_trigger_tilt','recovery_settle_tilt','recovery_settle_gyro','recovery_settle_s','recovery_yaw_trigger_tilt','recovery_yaw_settle_tilt','recovery_tilt_filter_tau_s','recovery_filtered_trigger_tilt','recovery_filtered_settle_tilt','recovery_raw_blend_margin','recovery_soft_blend_start','recovery_soft_blend_stop']}


    def adaptive_threshold(self,obs,key,default):
        begin=float(torch.tensor(float(self.metadata['recovery_extension_begin']),dtype=torch.float32))
        end=float(torch.tensor(float(self.metadata['recovery_extension_end']),dtype=torch.float32))
        speed=obs[:,7:9].clamp(min=0.).amax(-1).double()
        weight=((speed-begin)/(end-begin)).clamp(0.,1.);weight=weight.square()*(3.-2.*weight)
        target=float(self.metadata.get('extended_recovery_'+key,default if isinstance(default,(int,float)) else 0.))
        if self.metadata.get('cadence_mixed_rule')=='normalized_squared_commands_yaw_priority_recovery':
            y=obs[:,7].double().clamp(min=0.);z=obs[:,8].double().clamp(min=0.)
            u=(2.*z.square()/(y.square()+z.square()).clamp(min=1.e-12)).clamp(0.,1.);u=u.square()*(3.-2.*u)
            target=target+u*(float(self.metadata['yaw_extended_recovery_'+key])-target)
        return default+weight*(target-default)

    def cadence_rate(self,obs):
        m=self.metadata
        scalar=lambda key:float(torch.tensor(float(m[key]),dtype=torch.float32))
        smooth=lambda x:x.clamp(0.,1.).square()*(3.-2.*x.clamp(0.,1.))
        y=obs[:,7].double();z=obs[:,8].double();x=obs[:,6].double()
        reference=scalar('cadence_y_reference')
        gate=smooth((y-scalar('cadence_y_begin'))/(scalar('cadence_y_end')-scalar('cadence_y_begin')))
        if m.get('runtime_contract')=='s10_continuous_dominance_v4':
            domain=y.square()/(y.square()+z.square()).clamp(min=1.e-12)
        else:
            domain=smooth((float(torch.tensor(.02,dtype=torch.float32))-z.abs())/float(torch.tensor(.01,dtype=torch.float32)))
        domain*=smooth((float(torch.tensor(.06,dtype=torch.float32))-x.abs())/float(torch.tensor(.03,dtype=torch.float32)))
        fraction=float(m['cadence_fraction']);fraction=fraction*fraction*(3.-2.*fraction)
        rate=(y/reference).clamp(1.,float(m['cadence_max_ratio'])).pow(float(m['cadence_power']))
        return 1.+fraction*gate*domain*(rate-1.)

    def update(self,obs,yaw,time):
        tau=self.recovery.get('tilt_filter_tau_s',0.) if self.recovery else 0.
        if tau>0.:
            self.filtered_gravity+=self.dt/(tau+self.dt)*(obs[:,3:5].double()-self.filtered_gravity)
        lateral=(obs[:,7]>self.minimum)&(obs[:,7]<self.maximum)&(obs[:,6].abs()<self.other)&(obs[:,8]>-.02)
        yaw_mode=(obs[:,8]>self.minimum)&(obs[:,8]<self.maximum)&(obs[:,6].abs()<self.other)&(obs[:,7]>-.02)
        active=(lateral|(yaw_mode&self.yaw_enabled))&(time>=self.activation_time)
        first=active&(~self.active|((yaw_mode!=self.last_yaw_mode)&self.reset_on_mode_change))
        self.elapsed=torch.where(first|~active,0.,self.elapsed+self.dt)
        reference=self.reference+(obs[:,8].double()*self.dt if self.yaw_enabled else 0.)
        self.reference=torch.where(first,yaw.double(),reference)
        if self.recovery:
            tilt=torch.linalg.vector_norm(obs[:,3:5],dim=-1)
            positive_y=obs[:,7].double().clamp(min=0.);positive_z=obs[:,8].double().clamp(min=0.)
            fraction=positive_z/(positive_y+positive_z).clamp(min=1.e-12)
            filter_weight=positive_y/(positive_y+positive_z).clamp(min=1.e-12) if self.lateral_filter else torch.ones_like(fraction)
            trigger=self.recovery['trigger_tilt']+fraction*(self.recovery.get('yaw_trigger_tilt',self.recovery['trigger_tilt'])-self.recovery['trigger_tilt'])
            settle=self.recovery['settle_tilt']+fraction*(self.recovery.get('yaw_settle_tilt',self.recovery['settle_tilt'])-self.recovery['settle_tilt'])
            trigger=self.adaptive_threshold(obs,'trigger_tilt',trigger)
            settle=self.adaptive_threshold(obs,'settle_tilt',settle)
            hit=active&(tilt>trigger)
            filtered_tilt=torch.linalg.vector_norm(self.filtered_gravity,dim=-1)*filter_weight
            if tau>0.:hit|=active&(filtered_tilt>self.adaptive_threshold(obs,'filtered_trigger_tilt',self.recovery['filtered_trigger_tilt']))
            self.recovering=(self.recovering|hit)&active
            self.settled=torch.where(hit|~active,0,self.settled)
            quiet=(tilt<settle)&(torch.linalg.vector_norm(obs[:,:2]*4.,dim=-1)<self.recovery['settle_gyro'])
            if tau>0.:quiet&=(filter_weight==0.)|(filtered_tilt<self.adaptive_threshold(obs,'filtered_settle_tilt',self.recovery['filtered_settle_tilt']))
            self.settled=torch.where(self.recovering&quiet,self.settled+1,0)
            self.elapsed=torch.where(self.recovering,0.,self.elapsed)
            if not self.preserve_heading_on_recovery:self.reference=torch.where(self.recovering,yaw.double(),self.reference)
            done=self.settled>=round(self.recovery['settle_s']/self.dt)
            self.recovering&=~done
            self.settled=torch.where(done,0,self.settled)
        self.active=active
        self.last_yaw_mode=yaw_mode
        period=torch.where(yaw_mode,self.yaw_periods,self.periods)
        advanced=torch.remainder(self.cadence_excess+self.dt*(self.cadence_rate(obs)-1.)/period,1.)
        self.cadence_excess=torch.where(~active|(self.elapsed==0.),0.,advanced)
        phase=torch.remainder(self.elapsed/period+self.cadence_excess,1.)
        blend=torch.clamp(self.elapsed/self.transition,0.,1.);blend=blend.square()*(3.-2.*blend)
        if self.recovery:
            margin=self.recovery.get('raw_blend_margin',0.)
            if margin>0.:
                factor=((trigger-tilt)/margin).clamp(0.,1.).double()
                blend*=factor.square()*(3.-2.*factor)
            start=self.adaptive_threshold(obs,'soft_blend_start',self.recovery.get('soft_blend_start',0.));stop=self.adaptive_threshold(obs,'soft_blend_stop',self.recovery.get('soft_blend_stop',0.))
            if tau>0. and self.recovery.get('soft_blend_stop',0.)>self.recovery.get('soft_blend_start',0.)>0.:
                factor=((stop-filtered_tilt)/(stop-start)).clamp(0.,1.)
                blend*=factor.square()*(3.-2.*factor)
        difference=yaw.double()-self.reference
        heading=torch.clamp(torch.atan2(torch.sin(difference),torch.cos(difference)),-.5,.5)
        heading=torch.where(active,heading,0.)
        high=(obs[:,7]>self.range_y_on)|(obs[:,8]>self.range_yaw_on)
        low=(obs[:,7]<self.range_y_off)&(obs[:,8]<self.range_yaw_off)
        self.range_high=torch.where(high,True,torch.where(low,False,self.range_high))
        acceleration=self.range_omega**2*(self.range_high.double()-self.range_blend)-2.*self.range_omega*self.range_velocity
        self.range_velocity+=self.dt*acceleration
        self.range_blend=(self.range_blend+self.dt*self.range_velocity).clamp(0.,1.)
        return torch.stack([phase,blend,heading],-1).to(obs.dtype)
