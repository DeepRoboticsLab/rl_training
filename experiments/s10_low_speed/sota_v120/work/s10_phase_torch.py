"""Exportable phase-conditioned S10 policy.

Input: original SDK observation (57), phase fraction, transition blend,
integrated heading error. A small SDK adapter supplies the final three values.
The baseline is returned exactly outside the specialized lateral region.
"""
import torch
import math
from torch import nn
from s10_phase_gait import DEFAULT_POSITION,ACTION_SCALE


class PhaseLateralPolicy(nn.Module):
    def __init__(self,baseline,parameters,yaw_enabled=False,yaw_stride_scale=1.,yaw_parameters=None,
                 smooth_swing=False,lift_fraction=.25,return_margin=.15,support_y_scale=1.,wheel_pass_gain=0.,fast_lift=True,balanced_wheels=False,crawl_order=False,lateral_only_wheel_balance=False):
        super().__init__()
        self.baseline=baseline
        self.yaw_enabled=yaw_enabled
        self.yaw_stride_scale=yaw_stride_scale
        self.smooth_swing=smooth_swing;self.lift_fraction=lift_fraction;self.return_margin=return_margin
        self.support_y_scale=support_y_scale;self.wheel_pass_gain=wheel_pass_gain
        self.fast_lift=fast_lift;self.balanced_wheels=balanced_wheels
        self.crawl_order=crawl_order
        self.lateral_only_wheel_balance=lateral_only_wheel_balance
        if yaw_parameters is not None and len(parameters)!=len(yaw_parameters):
            # Optional support-envelope fields retain their historical defaults
            # in the shorter bank, so adding lateral fields cannot alter yaw.
            def padded(values,length):
                values=list(values)
                defaults={17:1.,18:.10004171361154007,19:values[17] if len(values)>17 else 1.,
                          20:0.,21:.08,22:1.,23:0.,24:0.,25:0.,26:.2}
                while len(values)<length:values.append(defaults[len(values)])
                return values
            length=max(len(parameters),len(yaw_parameters))
            parameters=padded(parameters,length);yaw_parameters=padded(yaw_parameters,length)
        self.register_buffer('lateral_crawl_offsets',torch.tensor([0.,.25,.5,.75]))
        self.register_buffer('yaw_crawl_offsets',torch.tensor([0.,.25,.75,.5]))
        self.register_buffer('parameters_gait',torch.tensor(parameters,dtype=torch.float32))
        self.register_buffer('parameters_yaw',None if yaw_parameters is None else torch.tensor(yaw_parameters,dtype=torch.float32))
        self.register_buffer('default_position',torch.tensor(DEFAULT_POSITION,dtype=torch.float32))
        self.register_buffer('action_scale',torch.tensor(ACTION_SCALE,dtype=torch.float32))
        self.register_buffer('side',torch.tensor([1.,-1.,1.,-1.]))
        self.register_buffer('fore',torch.tensor([1.,1.,-1.,-1.]))
        self.smoothing=float(parameters[17]) if len(parameters)>17 else 1.
        self.wheel_smoothing=float(parameters[19]) if len(parameters)>19 else self.smoothing
        self.register_buffer('smoothing_vector',torch.tensor([self.smoothing]*12+[self.wheel_smoothing]*4))
        self.knee_cos_max=math.cos(float(parameters[18])) if len(parameters)>18 else .995

    def forward(self,input):
        correction=torch.zeros_like(input[:,:16])
        return self.with_foot_correction(input,correction)

    def with_foot_correction(self,input,correction):
        obs=input[:,:57]
        parameters=self.parameters_gait
        if self.yaw_enabled and self.parameters_yaw is not None:
            yaw_mode=(obs[:,8:9]>0.)&(obs[:,7:8].abs()<.01)
            parameters=torch.where(yaw_mode,self.parameters_yaw[None,:],parameters[None,:])
        p=parameters if parameters.ndim==1 else [parameters[:,i:i+1] for i in range(parameters.shape[1])]
        gyro=obs[:,:3]*4.
        gravity=obs[:,3:6]
        phase=input[:,57:58]
        blend=torch.clamp(input[:,58:59],0.,1.)
        yaw_error=input[:,59:60]
        offsets=torch.cat([torch.zeros_like(phase),torch.full_like(phase,.5),
                           (.5+.25*p[15]).expand_as(phase),(.25*p[15]).expand_as(phase)],-1)
        if self.crawl_order:
            offsets=self.lateral_crawl_offsets.expand(input.shape[0],-1)
            if self.yaw_enabled:
                yaw_mode=(obs[:,8:9]>0.)&(obs[:,7:8].abs()<.01)
                offsets=torch.where(yaw_mode,self.yaw_crawl_offsets[None,:],offsets)
        leg_phase=torch.remainder(phase+offsets,1.)
        swing=torch.clamp((leg_phase-p[4])/(1.-p[4]),0.,1.)
        velocity_y=obs[:,7:8]
        if self.yaw_enabled:velocity_y=velocity_y+obs[:,8:9]*self.fore*.2277*self.yaw_stride_scale
        stride=velocity_y*p[3]*p[4]*p[14]
        if self.smooth_swing:
            u=torch.clamp((swing-self.return_margin)/(1.-2.*self.return_margin),0.,1.)
            smooth=u.pow(3)*(10.-15.*u+6.*u.square())
            moving_swing=-stride*.5-stride*(1.-p[4])/p[4]*swing+stride/p[4]*smooth
            up=torch.clamp(swing/self.lift_fraction,0.,1.)
            down=torch.clamp((1.-swing)/self.lift_fraction,0.,1.)
            lift_shape=up.pow(3)*(10.-15.*up+6.*up.square())*down.pow(3)*(10.-15.*down+6.*down.square())
            if not self.fast_lift:lift_shape=torch.sin(torch.pi*swing).square()
        else:
            moving_swing=-stride*.5+stride*(.5-.5*torch.cos(torch.pi*swing))
            lift_shape=torch.sin(torch.pi*swing).square()
        moving_y=torch.where(leg_phase<p[4],stride*(.5-leg_phase/p[4]),moving_swing)
        anticipated=torch.clamp((torch.remainder(leg_phase+.04,1.)-p[4])/(1.-p[4]),0.,1.)
        envelope=torch.sin(torch.pi*anticipated).square()
        if len(p)>20:
            distance=torch.remainder(leg_phase-p[4]+p[20],1.)
            up=torch.clamp(distance/torch.clamp(p[20],min=.001),0.,1.)
            down=torch.clamp((1.-p[4]+p[20]+p[21]-distance)/torch.clamp(p[21],min=.001),0.,1.)
            plateau=up.square()*(3.-2.*up)*down.square()*(3.-2.*down)
            envelope=torch.where(p[20]>0.,plateau,envelope)
        shift_y=self.support_y_scale*p[16]*torch.sum(envelope*self.side,dim=-1,keepdim=True)
        shift_x=p[16]*torch.sum(envelope*self.fore,dim=-1,keepdim=True)
        if len(p)>22:shift_x=shift_x*p[22]
        foot_y=self.side*(p[1]-.0574)+p[2]+moving_y+p[6]*gravity[:,1:2]-p[8]*gyro[:,0:1]+shift_y
        yaw_rate_error=gyro[:,2:3]-obs[:,8:9] if self.yaw_enabled else gyro[:,2:3]
        foot_y=foot_y+(p[12]*yaw_rate_error+p[13]*yaw_error)*self.fore*.2277
        foot_x=(p[7]*gravity[:,0:1]+p[8]*gyro[:,1:2]+shift_x).expand_as(foot_y)
        foot_z=-(p[0]-.081)+p[5]*lift_shape
        foot_z=foot_z-p[9]*(gravity[:,1:2]*(self.side*p[1]+p[2])+gravity[:,0:1]*self.fore*.2277)
        delta=correction[:,:12].reshape(-1,4,3)
        foot_x=foot_x+delta[:,:,0]
        foot_y=foot_y+delta[:,:,1]
        # Swing-height corrections cannot cancel the reference lift.
        envelope_swing=lift_shape
        z_delta=torch.maximum(delta[:,:,2],-p[5]*.25)*envelope_swing
        z_delta+=torch.clamp(delta[:,:,2],-.004,.004)*(1.-envelope_swing)
        foot_z=foot_z+z_delta
        foot_x=torch.clamp(foot_x,-.10,.10)
        foot_y=torch.clamp(foot_y,-.18,.18)
        foot_z=torch.clamp(foot_z,-.45,-.15)
        lateral=self.side*(.0779+.045891)
        radius=torch.sqrt(foot_y.square()+foot_z.square())
        # atan2(y,-z) is within (-pi/2,pi/2) in the constrained workspace.
        hip=torch.asin(torch.clamp(lateral/radius,-.95,.95))-torch.atan(foot_y/(-foot_z))
        planar_z=torch.sin(hip)*foot_y+torch.cos(hip)*foot_z
        cosine=(foot_x.square()+planar_z.square()-2*.18**2)/(2*.18**2)
        knee_max=torch.cos(p[18]) if len(p)>18 else torch.ones_like(cosine)*self.knee_cos_max
        knee=self.fore*torch.acos(torch.minimum(torch.clamp(cosine,min=-.99),knee_max))
        hip_y=torch.atan(foot_x/(-planar_z))-torch.atan((.18*torch.sin(knee))/(.18+.18*torch.cos(knee)))
        joints=torch.stack([torch.clamp(hip,-.6,.6),hip_y,knee],dim=-1).flatten(start_dim=1)
        leg_actions=(joints-self.default_position[:12])/self.action_scale[:12]
        original=self.baseline(obs)
        wheel_error=yaw_rate_error+(p[24]*yaw_error if len(p)>24 else 0.)
        wheel_yaw=-p[10]*wheel_error
        if self.yaw_enabled:wheel_yaw=wheel_yaw+obs[:,8:9]
        wheel=wheel_yaw*(self.side*p[1]+p[2])/.081/5.+p[11]*original[:,12:16]+correction[:,12:16]
        if self.wheel_pass_gain:
            yaw_feedforward=obs[:,8:9]*(self.side*p[1]+p[2])/.081/5. if self.yaw_enabled else 0.
            wheel=wheel+self.wheel_pass_gain*(obs[:,37:41]*4.-yaw_feedforward)
        if self.balanced_wheels:
            unbalanced_wheel=wheel
            contact=(leg_phase<p[4]).to(input.dtype)
            y=foot_y+self.side*.0574
            arm=(y-(y*contact).sum(-1,keepdim=True)/torch.clamp(contact.sum(-1,keepdim=True),min=1.))*contact
            feedforward=obs[:,8:9]*y/.081/5. if self.yaw_enabled else torch.zeros_like(y)
            wheel=self.wheel_pass_gain*obs[:,37:41]*4.+(1.-self.wheel_pass_gain)*feedforward
            wheel=wheel-p[10]*wheel_error*arm/.081/5.+p[11]*original[:,12:16]+correction[:,12:16]
            if self.yaw_enabled and self.lateral_only_wheel_balance:
                yaw_mode=(obs[:,8:9]>0.)&(obs[:,7:8].abs()<.01)
                wheel=torch.where(yaw_mode,unbalanced_wheel,wheel)
        if len(p)>23:wheel=wheel+p[23]*obs[:,7:8]/.05
        if len(p)>25:
            from s10_kinematic_feedback import forward_velocity_torch
            estimated_x=forward_velocity_torch(obs,self.default_position,self.side,self.fore)
            mean=wheel.mean(-1,keepdim=True);previous_mean=obs[:,53:57].mean(-1,keepdim=True)
            alpha=p[26] if len(p)>26 else .2
            corrected_mean=previous_mean+alpha*(mean+p[25]*estimated_x/.081/5.-previous_mean)
            corrected=wheel-mean+corrected_mean
            wheel=torch.where(p[25]>0.,corrected,wheel)
        reference=torch.cat([leg_actions,wheel],dim=-1)
        smoothing=self.smoothing_vector
        if parameters.ndim==2:
            leg=p[17] if len(p)>17 else torch.ones_like(phase)
            wheel_smoothing=p[19] if len(p)>19 else leg
            smoothing=torch.cat([leg.expand(-1,12),wheel_smoothing.expand(-1,4)],-1)
        reference=obs[:,41:57]+smoothing*(reference-obs[:,41:57])
        magnitude=torch.abs(obs[:,6:9]).amax(-1,keepdim=True)
        activation=torch.clamp(obs[:,7:8]/.015,0.,1.)
        activation*=torch.clamp((.02-obs[:,6:7].abs())/.01,0.,1.)
        activation*=torch.clamp((.02-obs[:,8:9].abs())/.01,0.,1.)
        if self.yaw_enabled:
            yaw_activation=torch.clamp(obs[:,8:9]/.015,0.,1.)
            yaw_activation*=torch.clamp((.02-obs[:,6:7].abs())/.01,0.,1.)
            yaw_activation*=torch.clamp((.02-obs[:,7:8].abs())/.01,0.,1.)
            activation=torch.clamp(activation+yaw_activation,0.,1.)
        activation*=torch.clamp((.15-magnitude)/.09,0.,1.)
        activation*=blend
        return original+activation*(reference-original)


class TimedPhaseWrapper:
    """Simulation bridge; the same three states are supplied by the SDK patch."""
    def __init__(self,model,period,dt=.02,activation_time=3.,transition=2.):
        self.model=model
        self.period=period
        self.dt=dt
        self.time=0.
        self.activation_time=activation_time
        self.transition=transition
        self.heading=None

    def __call__(self,obs):
        if self.heading is None:
            self.heading=torch.zeros((len(obs),1),device=obs.device)
        active=(obs[:,7:8]>.005)&(obs[:,6:7].abs()<.01)&(obs[:,8:9].abs()<.01)
        self.heading=torch.where(active,torch.clamp(self.heading+obs[:,2:3]*4.*self.dt,-.5,.5),0.)
        elapsed=max(0.,self.time-self.activation_time)
        phase=torch.full_like(self.heading,(elapsed/self.period)%1.)
        blend=min(1.,elapsed/self.transition)
        blend=blend*blend*(3.-2.*blend)
        expanded=torch.cat([obs,phase,torch.full_like(phase,blend),self.heading],dim=-1)
        action=self.model(expanded)
        self.time+=self.dt
        return action
