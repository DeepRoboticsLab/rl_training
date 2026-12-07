"""Vectorized SDK clock using only measured IMU and SI commands."""
import torch


class PhaseClockTorch:
    def __init__(self,n,device,period,dt=.02,yaw_enabled=False,recovery=None,activation_time=3.,yaw_period=None,reset_on_mode_change=False,preserve_heading_on_recovery=False):
        self.period=period;self.dt=dt;self.yaw_enabled=yaw_enabled;self.recovery=recovery
        self.yaw_period=period if yaw_period is None else yaw_period
        self.reset_on_mode_change=reset_on_mode_change
        self.preserve_heading_on_recovery=preserve_heading_on_recovery
        self.activation_time=activation_time
        self.elapsed=torch.zeros(n,device=device,dtype=torch.float64)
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

    def update(self,obs,yaw,time):
        tau=self.recovery.get('tilt_filter_tau_s',0.) if self.recovery else 0.
        if tau>0.:
            self.filtered_gravity+=self.dt/(tau+self.dt)*(obs[:,3:5].double()-self.filtered_gravity)
        lateral=(obs[:,7]>.005)&(obs[:,7]<.15)&(obs[:,6].abs()<.01)&(obs[:,8].abs()<.01)
        yaw_mode=(obs[:,8]>.005)&(obs[:,8]<.15)&(obs[:,6].abs()<.01)&(obs[:,7].abs()<.01)
        active=(lateral|(yaw_mode&self.yaw_enabled))&(time>=self.activation_time)
        first=active&(~self.active|((yaw_mode!=self.last_yaw_mode)&self.reset_on_mode_change))
        self.elapsed=torch.where(first|~active,0.,self.elapsed+self.dt)
        reference=self.reference+(obs[:,8].double()*self.dt if self.yaw_enabled else 0.)
        self.reference=torch.where(first,yaw.double(),reference)
        if self.recovery:
            tilt=torch.linalg.vector_norm(obs[:,3:5],dim=-1)
            trigger=torch.where(yaw_mode,self.recovery.get('yaw_trigger_tilt',self.recovery['trigger_tilt']),self.recovery['trigger_tilt'])
            settle=torch.where(yaw_mode,self.recovery.get('yaw_settle_tilt',self.recovery['settle_tilt']),self.recovery['settle_tilt'])
            hit=active&(tilt>trigger)
            filtered_tilt=torch.linalg.vector_norm(self.filtered_gravity,dim=-1)
            if tau>0.:hit|=active&(filtered_tilt>self.recovery['filtered_trigger_tilt'])
            self.recovering=(self.recovering|hit)&active
            self.settled=torch.where(hit|~active,0,self.settled)
            quiet=(tilt<settle)&(torch.linalg.vector_norm(obs[:,:2]*4.,dim=-1)<self.recovery['settle_gyro'])
            if tau>0.:quiet&=filtered_tilt<self.recovery['filtered_settle_tilt']
            self.settled=torch.where(self.recovering&quiet,self.settled+1,0)
            self.elapsed=torch.where(self.recovering,0.,self.elapsed)
            if not self.preserve_heading_on_recovery:self.reference=torch.where(self.recovering,yaw.double(),self.reference)
            done=self.settled>=round(self.recovery['settle_s']/self.dt)
            self.recovering&=~done
            self.settled=torch.where(done,0,self.settled)
        self.active=active
        self.last_yaw_mode=yaw_mode
        period=torch.where(yaw_mode,self.yaw_periods,self.periods)
        phase=torch.remainder(self.elapsed/period,1.)
        blend=torch.clamp(self.elapsed/2.,0.,1.);blend=blend.square()*(3.-2.*blend)
        if self.recovery:
            margin=self.recovery.get('raw_blend_margin',0.)
            if margin>0.:
                factor=((trigger-tilt)/margin).clamp(0.,1.).double()
                blend*=factor.square()*(3.-2.*factor)
            start=self.recovery.get('soft_blend_start',0.);stop=self.recovery.get('soft_blend_stop',0.)
            if tau>0. and stop>start>0.:
                factor=((stop-filtered_tilt)/(stop-start)).clamp(0.,1.)
                blend*=factor.square()*(3.-2.*factor)
        difference=yaw.double()-self.reference
        heading=torch.clamp(torch.atan2(torch.sin(difference),torch.cos(difference)),-.5,.5)
        heading=torch.where(active,heading,0.)
        return torch.stack([phase,blend,heading],-1).to(obs.dtype)
