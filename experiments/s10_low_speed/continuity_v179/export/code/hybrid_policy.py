"""Our v120 low gait with a continuous handover to calibrated factory motion."""
import torch
from torch import nn
from history_policy import unpack_deployment
from continuous_policy import smooth


def interpolate(x,xs,ys):
    result=torch.zeros_like(x)+ys[0]
    for i in range(len(xs)-1):result=result+(ys[i+1]-ys[i])*((x-xs[i])/(xs[i+1]-xs[i])).clamp(0.,1.)
    return result


def saturate(x,start,end):
    a=((x-start)/(end-start)).clamp(0.,1.)
    return x-.5*(end-start)*a*a-(x-end).clamp(min=0.)


class HybridPolicy(nn.Module):
    def __init__(self,parent,heading_gain=1.,handover_y=(.06,.15),handover_yaw=(.09,.18)):
        super().__init__();self.original=parent.original;self.low=parent.low;self.estimator=parent.estimator;self.eligibility=parent.eligibility
        self.heading_gain=heading_gain;self.handover_y=handover_y;self.handover_yaw=handover_yaw
        self.register_buffer('offset',parent.forward_actor.correction[0]*.05)
        self.register_buffer('params',parent.forward_actor.action_parameters[0])
        self.register_buffer('leg_mask',parent.forward_actor.leg_mask)
        self.register_buffer('posture',parent.forward_actor.posture_pattern)
        self.register_buffer('hip',parent.forward_actor.hip_pattern)
        self.register_buffer('side',torch.tensor([1.,-1.,1.,-1.]))

    def forward(self,full):
        current,history=unpack_deployment(full);c=current[:,6:9]
        tilt=current[:,3:5].norm(dim=-1,keepdim=True)
        f=smooth(c[:,0:1]/.025)*smooth((.5-c[:,0:1])/.2)
        adjusted=c+f*self.offset
        raw=self.original(torch.cat([current[:,:6],adjusted,current[:,9:57]],-1))
        neutral=self.original(torch.cat([current[:,:6],c*0.,current[:,9:57]],-1))
        forward=raw+f*(self.params[0]-1.)*(raw-neutral)*self.leg_mask+f*self.params[1]*self.posture+f*self.params[2]*self.hip
        guard=((.35-tilt)/.10).clamp(0.,1.)
        factory=self.original(current[:,:57]);forward=factory+guard*(forward-factory)
        low_c=torch.cat([c[:,0:1],saturate(c[:,1:2],.05,.08),saturate(c[:,2:3],.09,.15)],-1)
        native_current=torch.cat([current[:,:6],low_c,current[:,9:]],-1)
        velocity=self.estimator(history).clamp(-1.,1.)
        native=self.low(native_current,velocity)
        positive=c[:,1:3].clamp(min=0.).amax(-1,keepdim=True)
        w=smooth(positive/.015)*smooth((.5-positive)/.2)*smooth((.06-c[:,0:1].abs())/.03)
        w=w*current[:,58:59].clamp(0.,1.)*((self.eligibility(current)-.2)/.6).clamp(0.,1.)*((.30-tilt)/.06).clamp(0.,1.)
        native=forward+w*(native-forward)
        mapped_y=interpolate(c[:,1:2].clamp(min=0.),[0.,.01,.025,.04,.05,.075,.1,.15,.2,.25,.3,.6],[0.,.261,.2695,.2746,.2775,.2845,.2897,.3012,.3077,.3169,.3304,.6])+c[:,1:2].clamp(max=0.)
        mapped_z=interpolate(c[:,2:3].clamp(min=0.),[0.,.01,.025,.05,.075,.1,.15,.2,.25,.3,.6],[0.,.278,.413,.4662,.4845,.4978,.5068,.5143,.5224,.5372,.6])+c[:,2:3].clamp(max=0.)
        mapped=torch.cat([c[:,0:1],mapped_y,mapped_z],-1)
        high=self.original(torch.cat([current[:,:6],mapped,current[:,9:57]],-1))
        hy=smooth((c[:,1:2]-self.handover_y[0])/(self.handover_y[1]-self.handover_y[0]))
        hz=smooth((c[:,2:3]-self.handover_yaw[0])/(self.handover_yaw[1]-self.handover_yaw[0]))
        h=1.-(1.-hy)*(1.-hz)
        h=h*guard
        heading_weight=smooth((.5-positive)/.2)*smooth((.06-c[:,0:1].abs())/.03)
        error=current[:,2:3]*4.-c[:,2:3]+.5*current[:,59:60]
        correction=-2.73515*error*self.side*.102414/(.081*5.)
        high=torch.cat([high[:,:12],high[:,12:]+self.heading_gain*heading_weight*correction],-1)
        return native+h*(high-native)
