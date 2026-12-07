"""Our v120 native gait and factory gait, with a dynamic handover state."""
import torch
from torch import nn
from continuous_policy import smooth
from hybrid_policy import saturate,interpolate


class StatefulPolicy(nn.Module):
    def __init__(self,parent,yaw_plateau=.10):
        super().__init__();self.original=parent.original;self.low=parent.low;self.estimator=parent.estimator;self.eligibility=parent.eligibility
        self.register_buffer('offset',parent.forward_actor.correction[0]*.05);self.register_buffer('params',parent.forward_actor.action_parameters[0])
        self.register_buffer('leg_mask',parent.forward_actor.leg_mask);self.register_buffer('posture',parent.forward_actor.posture_pattern);self.register_buffer('hip',parent.forward_actor.hip_pattern)
        self.register_buffer('side',torch.tensor([1.,-1.,1.,-1.]))
        self.yaw_plateau=yaw_plateau
    def forward_action(self,obs,command,actual_command,tilt):
        f=smooth(actual_command[:,0:1]/.025)*smooth((.5-actual_command[:,0:1])/.2)
        adjusted=command+f*self.offset
        raw=self.original(torch.cat([obs[:,:6],adjusted,obs[:,9:57]],-1))
        neutral=self.original(torch.cat([obs[:,:6],command*0.,obs[:,9:57]],-1))
        result=raw+f*(self.params[0]-1.)*(raw-neutral)*self.leg_mask+f*self.params[1]*self.posture+f*self.params[2]*self.hip
        base=self.original(torch.cat([obs[:,:6],command,obs[:,9:57]],-1))
        guard=((.35-tilt)/.10).clamp(0.,1.)
        return base+guard*(result-base)
    def forward(self,full):
        current=full[:,-77:-1];history=torch.cat([full[:,:513],current[:,:57]],-1);h=full[:,-1:].clamp(0.,1.)
        c=current[:,6:9];tilt=current[:,3:5].norm(dim=-1,keepdim=True)
        base=self.forward_action(current[:,:57],c,c,tilt)
        low_y=interpolate(c[:,1:2].clamp(min=0.),[0.,.005,.01,.015,.025,.035,.05,.06,.07,.08,.09],[0.,.019,.025,.03,.035,.04,.05,.055,.055,.055,.055])+c[:,1:2].clamp(max=0.)
        low_c=torch.cat([c[:,0:1],low_y,saturate(c[:,2:3],.08,.12)],-1)
        low_current=torch.cat([current[:,:6],low_c,current[:,9:]],-1)
        native_base=self.forward_action(current[:,:57],low_c,c,tilt)
        low=self.low(low_current,self.estimator(history).clamp(-1.,1.))
        positive=c[:,1:3].clamp(min=0.).amax(-1,keepdim=True)
        opposite=smooth((.02-torch.clamp(-c[:,1:3],min=0.).amax(-1,keepdim=True))/.01)
        cross=smooth((.06-c[:,0:1].abs())/.03)
        w=smooth(positive/.015)*smooth((.5-positive)/.2)*opposite*cross*current[:,58:59].clamp(0.,1.)
        w=w*((self.eligibility(current)-.2)/.6).clamp(0.,1.)*((.30-tilt)/.06).clamp(0.,1.)
        native=native_base+w*(low-native_base)
        # Matched response plateaus across the hysteresis overlap; smoothly rejoin
        # the physical command beyond the overlap, rather than returning to a dead zone.
        y_goal=.068+smooth((c[:,1:2]-.085)/.035)*(c[:,1:2]-.068)
        z_goal=self.yaw_plateau+smooth((c[:,2:3]-.12)/.06)*(c[:,2:3]-self.yaw_plateau)
        y_goal=y_goal*smooth(c[:,1:2]/.015);z_goal=z_goal*smooth(c[:,2:3]/.015)
        mapped_y=interpolate(y_goal.clamp(min=0.),[0.,.00284,.02689,.0377,.0424,.068,.1083,.1522,.207,.251,.302,.37643,.44208,.50934,.6],[0.,.26,.28,.28717,.28937,.2934,.29624,.30152,.31055,.31959,.33395,.36,.4,.5,.6])+c[:,1:2].clamp(max=0.)
        mapped_z=interpolate(z_goal.clamp(min=0.),[0.,.01,.025,.05,.075,.1,.15,.2,.25,.3,.6],[0.,.278,.413,.4662,.4845,.4978,.5068,.5143,.5224,.5372,.6])+c[:,2:3].clamp(max=0.)
        # Feedback uses deployable proprioception only.  The history observer is
        # reliable for translation, but is deliberately excluded from the yaw gait.
        velocity=self.estimator(history).clamp(-1.,1.)
        pure_y=smooth(c[:,1:2]/.015)*smooth((.01-c[:,2:3].abs())/.01)
        yaw_rate=history.reshape(-1,10,57)[:,:,2].mean(1,keepdim=True)*4.
        mapped_y=mapped_y+pure_y*(.10*(y_goal-velocity[:,1:2])).clamp(-.02,.02)
        mapped_z=mapped_z+smooth(c[:,2:3]/.015)*(.08*(z_goal-yaw_rate)).clamp(-.02,.02)
        domain=cross*opposite*smooth((.5-positive)/.2)
        mapped_y=c[:,1:2]+domain*(mapped_y-c[:,1:2]);mapped_z=c[:,2:3]+domain*(mapped_z-c[:,2:3])
        mapped=torch.cat([c[:,0:1],mapped_y,mapped_z],-1)
        high=self.forward_action(current[:,:57],mapped,c,tilt)
        # All clock-dependent terms vanish before a clock-domain exit.
        heading_weight=smooth(c[:,1:2]/.015)*smooth((.01-c[:,2:3].abs())/.01)*smooth((.5-positive)/.2)*cross*opposite
        error=current[:,2:3]*4.-c[:,2:3]+.5*current[:,59:60]
        correction=-2.73515*error*self.side*.102414/(.081*5.)
        high=torch.cat([high[:,:12],high[:,12:]+heading_weight*correction],-1)
        return native+h*(high-native)
