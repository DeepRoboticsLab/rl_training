"""Parameterized low-speed lateral gait with explicit phase and body feedback.

This prototype uses the official S10 kinematic dimensions and the same PD/action
interface. It is tested in physics before any SDK deployment patch is produced.
"""
import numpy as np
import onnxruntime as ort

DEFAULT_PARAMETERS=[.449,.09,0.,1.2,.8,.02,.15,.08,.005,1.,4.,0.,.15,.3,1.4,1.,.005]
PARAMETER_NAMES=['height','half_width','com_y','period','duty','lift',
                 'roll_position','pitch_position','angular_damping','level_gain',
                 'yaw_wheel_gain','neutral_wheel_gain','yaw_foot_gain','heading_foot_gain',
                 'stride_gain','phase_spread','support_shift']
PARAMETER_NAMES+=['leg_smoothing','minimum_knee_flexion','wheel_smoothing','support_lead',
                  'support_tail','support_x_scale','common_wheel_feedforward','wheel_heading_gain']
PARAMETER_NAMES+=['forward_velocity_feedback','common_wheel_filter']
DEFAULT_POSITION=np.array([.05,-.35,.65,-.05,-.35,.65,.05,.35,-.65,-.05,.35,-.65,0,0,0,0])
ACTION_SCALE=np.array([.125,.25,.25]*4+[5.]*4)


def reference_numpy(obs,phase,parameters,yaw_error=0.,smooth_swing=False,lift_fraction=.25,return_margin=.15,support_y_scale=1.,wheel_pass_gain=0.,fast_lift=True,balanced_wheels=False,crawl_order=False,lateral_only_wheel_balance=False):
    parameters=list(parameters)
    knee_min=parameters[18] if len(parameters)>18 else .10004171361154007
    support_lead=parameters[20] if len(parameters)>20 else None
    support_tail=parameters[21] if len(parameters)>21 else None
    support_x_scale=parameters[22] if len(parameters)>22 else 1.
    wheel_common=parameters[23] if len(parameters)>23 else 0.
    wheel_heading=parameters[24] if len(parameters)>24 else 0.
    forward_gain=parameters[25] if len(parameters)>25 else 0.
    common_filter=parameters[26] if len(parameters)>26 else .2
    parameters=parameters[:17]+[0.,0.,1.,0.,0.][max(0,len(parameters[:17])-12):]
    h,width,com,period,duty,lift,roll_gain,pitch_gain,damping,level,yaw_gain,wheel_gain,yaw_foot,heading_foot,stride_gain,spread,shift=parameters
    gyro=obs[:3]*4.
    gravity=obs[3:6]
    target=float(obs[7])
    side=np.array([1.,-1.,1.,-1.])
    fore=np.array([1.,1.,-1.,-1.])
    offsets=np.array([0.,.25,.5,.75]) if crawl_order else np.array([0.,.5,.5+.25*spread,.25*spread])
    leg_phase=np.remainder(phase+offsets,1.)
    swing=np.clip((leg_phase-duty)/(1.-duty),0.,1.)
    stride=target*period*duty*stride_gain
    if smooth_swing:
        u=np.clip((swing-return_margin)/(1.-2.*return_margin),0.,1.)
        smooth=u**3*(10.-15.*u+6.*u*u)
        moving_swing=-stride*.5-stride*(1.-duty)/duty*swing+stride/duty*smooth
        up=np.clip(swing/lift_fraction,0.,1.);down=np.clip((1.-swing)/lift_fraction,0.,1.)
        lift_shape=(up**3*(10.-15.*up+6.*up*up))*(down**3*(10.-15.*down+6.*down*down)) if fast_lift else np.sin(np.pi*swing)**2
    else:
        moving_swing=-stride*.5+stride*(.5-.5*np.cos(np.pi*swing))
        lift_shape=np.sin(np.pi*swing)**2
    moving_y=np.where(leg_phase<duty,stride*(.5-leg_phase/duty),moving_swing)
    anticipated=np.clip((np.remainder(leg_phase+.04,1.)-duty)/(1.-duty),0.,1.)
    envelope=np.sin(np.pi*anticipated)**2
    if support_lead is not None and support_lead>0.:
        distance=np.remainder(leg_phase-duty+support_lead,1.)
        up=np.clip(distance/support_lead,0.,1.)
        down=np.clip((1.-duty+support_lead+support_tail-distance)/support_tail,0.,1.)
        envelope=up*up*(3.-2.*up)*down*down*(3.-2.*down)
    shift_y=support_y_scale*shift*np.sum(envelope*side)
    shift_x=support_x_scale*shift*np.sum(envelope*fore)
    foot_y=side*(width-.0574)+com+moving_y+roll_gain*gravity[1]-damping*gyro[0]+shift_y
    foot_y=foot_y+(yaw_foot*gyro[2]+heading_foot*yaw_error)*fore*.2277
    foot_x=np.full(4,pitch_gain*gravity[0]+damping*gyro[1]+shift_x)
    foot_z=-(h-.081)+lift*lift_shape
    foot_z=foot_z-level*(gravity[1]*(side*width+com)+gravity[0]*fore*.2277)
    foot_x=np.clip(foot_x,-.10,.10)
    foot_y=np.clip(foot_y,-.18,.18)
    foot_z=np.clip(foot_z,-.45,-.15)
    lateral=side*(.0779+.045891)
    radius=np.sqrt(foot_y**2+foot_z**2)
    hip=np.arcsin(np.clip(lateral/radius,-.95,.95))-np.arctan2(foot_y,-foot_z)
    planar_z=np.sin(hip)*foot_y+np.cos(hip)*foot_z
    cosine=(foot_x**2+planar_z**2-2*.18**2)/(2*.18**2)
    knee=fore*np.arccos(np.clip(cosine,-.99,np.cos(knee_min)))
    hip_y=np.arctan2(foot_x,-planar_z)-np.arctan2(.18*np.sin(knee),.18+.18*np.cos(knee))
    joints=np.stack([np.clip(hip,-.6,.6),hip_y,knee],-1).reshape(12)
    action=np.zeros(16)
    action[:12]=(joints-DEFAULT_POSITION[:12])/ACTION_SCALE[:12]
    # S10 wheel axes are -Y: positive joint speed rolls the base along -X.
    wheel_error=gyro[2]+wheel_heading*yaw_error
    action[12:]=-yaw_gain*wheel_error*(side*width+com)/.081/5.
    action[12:]+=wheel_common*target/.05
    action[12:]+=wheel_pass_gain*obs[37:41]*4.
    if balanced_wheels:
        contact=(leg_phase<duty).astype(float)
        y=foot_y+side*.0574
        arm=(y-np.sum(y*contact)/max(1.,contact.sum()))*contact
        action[12:]=-yaw_gain*wheel_error*arm/.081/5.+wheel_pass_gain*obs[37:41]*4.+wheel_common*target/.05
    if forward_gain>0.:
        from s10_kinematic_feedback import forward_velocity_numpy
        mean=action[12:].mean();previous_mean=obs[53:57].mean()
        corrected_mean=previous_mean+common_filter*(mean+forward_gain*forward_velocity_numpy(obs)/.081/5.-previous_mean)
        action[12:]+=corrected_mean-mean
    return action.astype(np.float32)


class PhaseGaitNumpy:
    def __init__(self,baseline_path,parameters=None,transition=2.):
        options=ort.SessionOptions()
        options.intra_op_num_threads=1
        self.session=ort.InferenceSession(str(baseline_path),sess_options=options,providers=['CPUExecutionProvider'])
        self.parameters=np.array(parameters if parameters is not None else DEFAULT_PARAMETERS)
        self.transition=transition
        self.yaw_error=0.
        self.previous_time=None
        self.measured_heading=None
        self.reference_heading=None

    def set_orientation(self,rotation):
        self.measured_heading=float(np.arctan2(rotation[1,0],rotation[0,0]))

    def __call__(self,obs,time):
        original=self.session.run(['actions'],{'obs':obs[None]})[0][0]
        if obs[7]<=.005 or abs(obs[6])>.01 or abs(obs[8])>.01:
            self.yaw_error=0.
            self.previous_time=None
            self.reference_heading=None
            return original
        dt=.02 if self.previous_time is None else np.clip(time-self.previous_time,0.,.04)
        self.previous_time=time
        self.yaw_error=float(np.clip(self.yaw_error+obs[2]*4.*dt,-.5,.5))
        if self.measured_heading is not None:
            if self.reference_heading is None:
                self.reference_heading=self.measured_heading
            difference=self.measured_heading-self.reference_heading
            self.yaw_error=float(np.clip(np.arctan2(np.sin(difference),np.cos(difference)),-.5,.5))
        elapsed=max(0.,time-4.)
        blend=np.clip(elapsed/self.transition,0.,1.)
        blend=blend*blend*(3.-2.*blend)
        reference=reference_numpy(obs,np.remainder(elapsed/self.parameters[3],1.),self.parameters,self.yaw_error)
        reference[12:]+=self.parameters[11]*original[12:]
        smoothing=float(self.parameters[17]) if len(self.parameters)>17 else 1.
        wheel_smoothing=float(self.parameters[19]) if len(self.parameters)>19 else smoothing
        smoothing_vector=np.array([smoothing]*12+[wheel_smoothing]*4)
        reference=obs[41:57]+smoothing_vector*(reference-obs[41:57])
        return (original+blend*(reference-original)).astype(np.float32)
