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
        self.cadence_metadata=metadata;self.cadence_v4=metadata.get('runtime_contract')=='s10_continuous_dominance_v4';self.cadence_v3=metadata.get('runtime_contract') in ['s10_continuous_cadence_v3','s10_continuous_dominance_v4']
        self.cadence_excess=0.
        if self.cadence_v3:
            assert metadata.get('history_layout')==('9past57_then_current76_dominance_v4' if self.cadence_v4 else '9past57_then_current76_cadence_v3')
            if self.cadence_v4:
                assert metadata.get('cadence_mixed_rule') in ['normalized_squared_commands','normalized_squared_commands_yaw_priority_recovery']
                if metadata.get('cadence_mixed_rule')=='normalized_squared_commands_yaw_priority_recovery':
                    assert metadata.get('recovery_mixed_rule')=='smooth_yaw_dominance_saturates_at_equal_commands'
                    for key in ['trigger_tilt','settle_tilt','filtered_trigger_tilt','filtered_settle_tilt','soft_blend_start','soft_blend_stop']:assert np.isfinite(float(metadata['yaw_extended_recovery_'+key]))
                else:assert 'recovery_mixed_rule' not in metadata
            for cadence_key in ['cadence_y_reference','cadence_y_begin','cadence_y_end','cadence_max_ratio','cadence_power','cadence_fraction']:assert np.isfinite(float(metadata[cadence_key]))
            assert 0.<=float(metadata['cadence_fraction'])<=1. and float(metadata['cadence_y_end'])>float(metadata['cadence_y_begin'])==float(metadata['cadence_y_reference'])>0.
            assert float(metadata['continuous_rate_reference'])==0.
        self.velocity_history_frames=int(metadata.get('velocity_history_frames','0'))
        self.velocity_history=self.velocity_history_frames>0
        assert self.dimension in (57,76) or (self.dimension>76 and self.dimension%57==0) or (self.velocity_history and self.dimension in [57*(self.velocity_history_frames-1)+76,57*(self.velocity_history_frames-1)+77])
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
        self.continuous_clock=metadata.get('continuous_phase_clock')=='1'
        self.continuous_mixed=metadata.get('continuous_mixed_clock')=='1'
        self.rate_reference=float(metadata.get('continuous_rate_reference','0'))
        self.rate_max=float(metadata.get('continuous_rate_max','6'))
        self.rate_power=float(metadata.get('continuous_rate_power','1'))
        self.range_blend=0.;self.range_velocity=0.;self.range_high=False
        self.range_y_on=float(np.float32(metadata.get('range_y_on','.08')))
        self.range_y_off=float(np.float32(metadata.get('range_y_off','.07')))
        self.range_yaw_on=float(np.float32(metadata.get('range_yaw_on','.13')))
        self.range_yaw_off=float(np.float32(metadata.get('range_yaw_off','.11')))
        self.range_omega=float(metadata.get('range_transition_omega','3'))
        self.negative_other_min=float(np.float32(-.02))
        self.phase_cycles=0.
        self.command_min=float(__import__('numpy').float32(metadata.get('phase_command_min','.005')))
        self.command_max=float(__import__('numpy').float32(metadata.get('phase_command_max','.15')))
        self.other_max=float(__import__('numpy').float32(metadata.get('phase_other_command_max','.01')))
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

    def adaptive_threshold(self,obs,key,default):
        metadata=self.session.get_modelmeta().custom_metadata_map
        if metadata.get('adaptive_recovery')!='1':return default
        begin=float(np.float32(metadata['recovery_extension_begin']));end=float(np.float32(metadata['recovery_extension_end']))
        value=float(np.clip((max(float(obs[7]),float(obs[8]),0.)-begin)/(end-begin),0.,1.));value=value*value*(3.-2.*value)
        target=float(metadata.get('extended_recovery_'+key,default))
        if metadata.get('cadence_mixed_rule')=='normalized_squared_commands_yaw_priority_recovery':
            y=max(0.,float(obs[7]));z=max(0.,float(obs[8]));u=float(np.clip(2.*z*z/max(y*y+z*z,1.e-12),0.,1.));u=u*u*(3.-2.*u)
            target=target+u*(float(metadata['yaw_extended_recovery_'+key])-target)
        return default+value*(target-default)

    def recovery_threshold(self,obs,yaw_mode,settling):
        key='settle_tilt' if settling else 'trigger_tilt'
        lateral=self.recovery[key];turning=self.recovery.get('yaw_'+key,lateral)
        if not self.continuous_mixed:return turning if yaw_mode else lateral
        y=max(0.,float(obs[7]));z=max(0.,float(obs[8]));fraction=z/max(y+z,1.e-12)
        return self.adaptive_threshold(obs,key,lateral+fraction*(turning-lateral))

    def set_orientation(self,rotation):
        self.yaw=math.atan2(rotation[1,0],rotation[0,0])

    def set_torques(self,torques):
        self.torques=np.asarray(torques,dtype=np.float32)

    def cadence_rate(self,obs):
        m=self.cadence_metadata;scalar=lambda key:float(np.float32(m[key]))
        def smooth(value):
            u=float(np.clip(value,0.,1.));return u*u*(3.-2.*u)
        y=float(obs[7]);z=float(obs[8]);x=float(obs[6]);reference=scalar('cadence_y_reference')
        gate=smooth((y-scalar('cadence_y_begin'))/(scalar('cadence_y_end')-scalar('cadence_y_begin')))
        yaw_domain=y*y/max(y*y+z*z,1.e-12) if self.cadence_v4 else smooth((float(np.float32(.02))-abs(z))/float(np.float32(.01)))
        domain=yaw_domain*smooth((float(np.float32(.06))-abs(x))/float(np.float32(.03)))
        fraction=float(m['cadence_fraction']);fraction=fraction*fraction*(3.-2.*fraction)
        rate=float(np.clip(y/reference,1.,float(m['cadence_max_ratio'])))**float(m['cadence_power'])
        return 1.+fraction*gate*domain*(rate-1.)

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
            filter_weight=1.
            if self.continuous_mixed and self.session.get_modelmeta().custom_metadata_map.get('recovery_filter_lateral_only')=='1':
                positive_y=max(0.,float(obs[7]));positive_z=max(0.,float(obs[8]))
                filter_weight=positive_y/max(positive_y+positive_z,1.e-12)
            if tau>0.:self.filtered_gravity+=self.dt/(tau+self.dt)*(obs[3:5]-self.filtered_gravity)
            if self.continuous_clock:
                # Float32 constants match the SDK and ONNX comparison semantics.
                lateral=self.command_min<float(obs[7])<self.command_max and abs(float(obs[6]))<self.other_max and abs(float(obs[8]))<self.other_max
                yaw_mode=self.yaw_enabled and self.command_min<float(obs[8])<self.command_max and abs(float(obs[6]))<self.other_max and abs(float(obs[7]))<self.other_max
                if self.continuous_mixed:
                    lateral=self.command_min<float(obs[7])<self.command_max and abs(float(obs[6]))<self.other_max and float(obs[8])>self.negative_other_min
                    yaw_mode=self.yaw_enabled and self.command_min<float(obs[8])<self.command_max and abs(float(obs[6]))<self.other_max and float(obs[7])>self.negative_other_min
            else:
                lateral=.005<obs[7]<.15 and abs(obs[6])<.01 and abs(obs[8])<.01
                yaw_mode=self.yaw_enabled and .005<obs[8]<.15 and abs(obs[6])<.01 and abs(obs[7])<.01
            active=t>=(3. if self.cadence_v4 else 4.) and (lateral or yaw_mode)
            if active:
                if not self.active or (self.reset_on_mode_change and yaw_mode!=self.last_yaw_mode):
                    self.elapsed=0.;self.reference=self.yaw
                else:
                    self.elapsed+=self.dt
                    if self.yaw_enabled:self.reference+=float(obs[8])*self.dt
                if self.recovery:
                    tilt=float(np.linalg.norm(obs[3:5]))
                    filtered_tilt=float(np.linalg.norm(self.filtered_gravity))*filter_weight
                    trigger=self.recovery_threshold(obs,yaw_mode,False)
                    settle=self.recovery_threshold(obs,yaw_mode,True)
                    if tilt>trigger or (tau>0. and filtered_tilt>self.adaptive_threshold(obs,'filtered_trigger_tilt',self.recovery['filtered_trigger_tilt'])):
                        if not self.recovering:self.recovery_count+=1
                        self.recovering=True;self.settled=0.
                    if self.recovering:
                        self.elapsed=0.
                        if not self.preserve_heading_on_recovery:self.reference=self.yaw
                        quiet=tilt<settle and np.linalg.norm(obs[:2]*4.)<self.recovery['settle_gyro']
                        if tau>0.:quiet=quiet and (filter_weight==0. or filtered_tilt<self.adaptive_threshold(obs,'filtered_settle_tilt',self.recovery['filtered_settle_tilt']))
                        self.settled=self.settled+1 if quiet else 0.
                        if self.settled>=round(self.recovery['settle_s']/self.dt):
                            self.recovering=False;self.settled=0.
            else:
                self.elapsed=0.;self.recovering=False;self.settled=0.
            self.active=active
            self.last_yaw_mode=yaw_mode
            if self.cadence_v3:
                period=self.yaw_period if yaw_mode else self.period
                if active and self.elapsed!=0.:self.cadence_excess=(self.cadence_excess+self.dt*(self.cadence_rate(obs)-1.)/period)%1.
                else:self.cadence_excess=0.
                phase=(self.elapsed/period+self.cadence_excess)%1.
            elif self.rate_reference>0.:
                if active:
                    if self.elapsed==0.:self.phase_cycles=0.
                    else:
                        rate=float(np.clip(max(float(obs[7]),float(obs[8]),0.)/self.rate_reference,.05,self.rate_max))
                        self.phase_cycles=(self.phase_cycles+self.dt*rate**self.rate_power/(self.yaw_period if yaw_mode else self.period))%1.
                else:self.phase_cycles=0.
                phase=self.phase_cycles
            else:phase=(self.elapsed/(self.yaw_period if yaw_mode else self.period))%1.
            blend=min(1.,self.elapsed/self.transition);blend=blend*blend*(3.-2.*blend)
            if self.recovery:
                margin=self.recovery.get('raw_blend_margin',0.)
                if margin>0.:
                    trigger=self.recovery_threshold(obs,yaw_mode,False)
                    factor=float(np.clip((trigger-np.linalg.norm(obs[3:5]))/margin,0.,1.))
                    blend*=factor*factor*(3.-2.*factor)
                start=self.adaptive_threshold(obs,'soft_blend_start',self.recovery.get('soft_blend_start',0.));stop=self.adaptive_threshold(obs,'soft_blend_stop',self.recovery.get('soft_blend_stop',0.))
                if tau>0. and stop>start>0.:
                    adaptive=self.session.get_modelmeta().custom_metadata_map.get('adaptive_recovery')=='1'
                    effective=np.linalg.norm(self.filtered_gravity)*(filter_weight if adaptive else 1.)
                    factor=float(np.clip((stop-effective)/(stop-start),0.,1.))
                    blend*=factor*factor*(3.-2.*factor) if adaptive else 1.-filter_weight+filter_weight*factor*factor*(3.-2.*factor)
            difference=self.yaw-self.reference
            heading=np.clip(math.atan2(math.sin(difference),math.cos(difference)),-.5,.5) if active else 0.
            x=np.r_[obs,phase,blend,heading,self.torques/50.].astype(np.float32)
            if self.dimension==590:
                if float(obs[7])>self.range_y_on or float(obs[8])>self.range_yaw_on:self.range_high=True
                elif float(obs[7])<self.range_y_off and float(obs[8])<self.range_yaw_off:self.range_high=False
                acceleration=self.range_omega**2*(float(self.range_high)-self.range_blend)-2.*self.range_omega*self.range_velocity
                self.range_velocity+=self.dt*acceleration
                self.range_blend=float(np.clip(self.range_blend+self.dt*self.range_velocity,0.,1.))
                x=np.r_[x,np.float32(self.range_blend)].astype(np.float32)
            if self.velocity_history:
                if self.history is None:self.history=deque([obs.copy() for _ in range(self.history_frames)],maxlen=self.history_frames)
                else:self.history.append(obs.copy())
                x=np.r_[np.concatenate(list(self.history)[:-1]),x].astype(np.float32)
        self.last_input=x.copy()
        return self.session.run(['actions'],{'obs':x[None]})[0][0]
