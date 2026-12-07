"""Optional persistent-tilt recovery only for lateral operation.

Existing models without this metadata retain the original adapter behavior.
The current-frame SDK76 values are unchanged; optional history589 is handled
by the base bridge. No new terrain or velocity sensor is introduced.
"""
import numpy as np
from phase_onnx_bridge import PhaseOnnxBridge


class RecoveryBridge(PhaseOnnxBridge):
    def __init__(self,path,**kwargs):
        super().__init__(path,**kwargs)
        self.lateral_filter=self.session.get_modelmeta().custom_metadata_map.get('recovery_filter_lateral_only')=='1'
    def __call__(self,obs,t):
        yaw_mode=self.yaw_enabled and .005<obs[8]<.15 and abs(obs[6])<.01 and abs(obs[7])<.01
        if not(self.lateral_filter and yaw_mode and self.recovery):return super().__call__(obs,t)
        settings=self.recovery;tau=settings.get('tilt_filter_tau_s',0.)
        if tau>0.:self.filtered_gravity+=self.dt/(tau+self.dt)*(obs[3:5]-self.filtered_gravity)
        self.recovery={k:v for k,v in settings.items() if k not in ['tilt_filter_tau_s','filtered_trigger_tilt','filtered_settle_tilt']}
        try:return super().__call__(obs,t)
        finally:self.recovery=settings
