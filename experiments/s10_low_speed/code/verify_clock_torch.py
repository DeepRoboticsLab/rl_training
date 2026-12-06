import json
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
import torch
from s10_phase_clock import PhaseClockTorch

path=Path(sys.argv[1]);rows=np.loadtxt(sys.argv[2],delimiter=',')
metadata=ort.InferenceSession(str(path),providers=['CPUExecutionProvider']).get_modelmeta().custom_metadata_map
recovery={key:float(metadata['recovery_'+key]) for key in ['trigger_tilt','settle_tilt','settle_gyro','settle_s']} if metadata.get('recovery_enabled')=='1' else None
errors={}
for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
    clock=PhaseClockTorch(1,device,float(metadata['phase_period_s']),yaw_enabled=metadata.get('yaw_phase_enabled')=='1',
                          recovery=recovery,activation_time=4.,yaw_period=float(metadata.get('yaw_phase_period_s',metadata['phase_period_s'])),
                          reset_on_mode_change=metadata.get('reset_on_phase_mode_change')=='1',
                          preserve_heading_on_recovery=metadata.get('preserve_heading_on_recovery')=='1')
    maximum=0.
    for row in rows:
        step=int(row[0]);t=step*.02
        obs=torch.from_numpy(row[None,1:58].astype(np.float32)).to(device)
        yaw=torch.tensor([.02*np.sin(t*.3)],dtype=torch.float64,device=device)
        actual=clock.update(obs,yaw,t).cpu().numpy()[0]
        maximum=max(maximum,float(np.max(np.abs(actual-row[58:61]))))
    assert maximum<2e-5,(device,maximum)
    errors[device]=maximum
report={'torch_native_sdk_clock_max_abs_error':max(errors.values()),'device_errors':errors,'samples':len(rows)}
(path.parent/'clock_torch_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
