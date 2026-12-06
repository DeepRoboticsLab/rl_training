"""SDK-equivalent state adapter. No simulator ground-truth velocity is consumed."""
import math
import numpy as np
import onnxruntime as ort
from collections import deque


class PhaseOnnxBridge:
    def __init__(self,path,dt=.02,recovery=None):
        options=ort.SessionOptions();options.intra_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.dimension=self.session.get_inputs()[0].shape[1]
        metadata=self.session.get_modelmeta().custom_metadata_map
        self.velocity_history_frames=int(metadata.get('velocity_history_frames','0'))
        self.velocity_history=self.velocity_history_frames>0
        assert self.dimension in (57,76) or (self.dimension>76 and self.dimension%57==0) or (self.velocity_history and self.dimension==57*(self.velocity_history_frames-1)+76)
        self.history_frames=self.velocity_history_frames if self.velocity_history else int(metadata.get('history_frames',self.dimension//57 if self.dimension>76 else 1))
        self.history_stride=int(metadata.get('history_stride',1))
        self.history=None
        self.period=float(metadata.get('phase_period_s',1.))
        self.yaw_period=float(metadata.get('yaw_phase_period_s',self.period))
        self.reset_on_mode_change=metadata.get('reset_on_phase_mode_change')=='1'
        self.preserve_heading_on_recovery=metadata.get('preserve_heading_on_recovery')=='1'
        self.last_yaw_mode=False
        self.transition=float(metadata.get('phase_transition_s',2.))
        self.yaw_enabled=metadata.get('yaw_phase_enabled')=='1'
        self.dt=dt
        self.elapsed=0.
        self.active=False
        self.yaw=0.
        self.reference=0.
        self.torques=np.zeros(16,dtype=np.float32)
        self.recovery=recovery
        if self.recovery is None and metadata.get('recovery_enabled')=='1':
            self.recovery={key:float(metadata['recovery_'+key]) for key in ['trigger_tilt','settle_tilt','settle_gyro','settle_s']}
            if 'recovery_tilt_filter_tau_s' in metadata:
                self.recovery.update({key:float(metadata['recovery_'+key]) for key in ['tilt_filter_tau_s','filtered_trigger_tilt','filtered_settle_tilt']})
            for key in ['yaw_trigger_tilt','yaw_settle_tilt','raw_blend_margin','soft_blend_start','soft_blend_stop']:
                if 'recovery_'+key in metadata:self.recovery[key]=float(metadata['recovery_'+key])
        self.filtered_gravity=np.zeros(2,dtype=np.float64)
        self.recovering=False
        self.settled=0.
        self.recovery_count=0

    def set_orientation(self,rotation):
        self.yaw=math.atan2(rotation[1,0],rotation[0,0])

    def set_torques(self,torques):
        self.torques=np.asarray(torques,dtype=np.float32)

    def __call__(self,obs,t):
        if self.dimension>76 and not self.velocity_history:
            length=(self.history_frames-1)*self.history_stride+1
            if self.history is None:self.history=deque([obs.copy() for _ in range(length)],maxlen=length)
            else:self.history.append(obs.copy())
            x=np.concatenate([self.history[i*self.history_stride] for i in range(self.history_frames)]).astype(np.float32)
        elif self.dimension==57:
            x=obs
        else:
            tau=self.recovery.get('tilt_filter_tau_s',0.) if self.recovery else 0.
            if tau>0.:self.filtered_gravity+=self.dt/(tau+self.dt)*(obs[3:5]-self.filtered_gravity)
            lateral=.005<obs[7]<.15 and abs(obs[6])<.01 and abs(obs[8])<.01
            yaw_mode=self.yaw_enabled and .005<obs[8]<.15 and abs(obs[6])<.01 and abs(obs[7])<.01
            active=t>=4. and (lateral or yaw_mode)
            if active:
                if not self.active or (self.reset_on_mode_change and yaw_mode!=self.last_yaw_mode):
                    self.elapsed=0.;self.reference=self.yaw
                else:
                    self.elapsed+=self.dt
                    if self.yaw_enabled:self.reference+=float(obs[8])*self.dt
                if self.recovery:
                    tilt=float(np.linalg.norm(obs[3:5]))
                    filtered_tilt=float(np.linalg.norm(self.filtered_gravity))
                    trigger=self.recovery.get('yaw_trigger_tilt',self.recovery['trigger_tilt']) if yaw_mode else self.recovery['trigger_tilt']
                    settle=self.recovery.get('yaw_settle_tilt',self.recovery['settle_tilt']) if yaw_mode else self.recovery['settle_tilt']
                    if tilt>trigger or (tau>0. and filtered_tilt>self.recovery['filtered_trigger_tilt']):
                        if not self.recovering:self.recovery_count+=1
                        self.recovering=True;self.settled=0.
                    if self.recovering:
                        self.elapsed=0.
                        if not self.preserve_heading_on_recovery:self.reference=self.yaw
                        quiet=tilt<settle and np.linalg.norm(obs[:2]*4.)<self.recovery['settle_gyro']
                        if tau>0.:quiet=quiet and filtered_tilt<self.recovery['filtered_settle_tilt']
                        self.settled=self.settled+1 if quiet else 0.
                        if self.settled>=round(self.recovery['settle_s']/self.dt):
                            self.recovering=False;self.settled=0.
            else:
                self.elapsed=0.;self.recovering=False;self.settled=0.
            self.active=active
            self.last_yaw_mode=yaw_mode
            phase=(self.elapsed/(self.yaw_period if yaw_mode else self.period))%1.
            blend=min(1.,self.elapsed/self.transition);blend=blend*blend*(3.-2.*blend)
            if self.recovery:
                margin=self.recovery.get('raw_blend_margin',0.)
                if margin>0.:
                    trigger=self.recovery.get('yaw_trigger_tilt',self.recovery['trigger_tilt']) if yaw_mode else self.recovery['trigger_tilt']
                    factor=float(np.clip((trigger-np.linalg.norm(obs[3:5]))/margin,0.,1.))
                    blend*=factor*factor*(3.-2.*factor)
                start=self.recovery.get('soft_blend_start',0.);stop=self.recovery.get('soft_blend_stop',0.)
                if tau>0. and stop>start>0.:
                    factor=float(np.clip((stop-np.linalg.norm(self.filtered_gravity))/(stop-start),0.,1.))
                    blend*=factor*factor*(3.-2.*factor)
            difference=self.yaw-self.reference
            heading=np.clip(math.atan2(math.sin(difference),math.cos(difference)),-.5,.5) if active else 0.
            x=np.r_[obs,phase,blend,heading,self.torques/50.].astype(np.float32)
            if self.velocity_history:
                if self.history is None:self.history=deque([obs.copy() for _ in range(self.history_frames)],maxlen=self.history_frames)
                else:self.history.append(obs.copy())
                x=np.r_[np.concatenate(list(self.history)[:-1]),x].astype(np.float32)
        self.last_input=x.copy()
        return self.session.run(['actions'],{'obs':x[None]})[0][0]
