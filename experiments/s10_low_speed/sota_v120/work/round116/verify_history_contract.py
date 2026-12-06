"""Manual, Torch/GPU-style and SDK/Python history must agree exactly."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round60')]
from phase_onnx_bridge import PhaseOnnxBridge
from factory_history_policy import HistoryBuffer
p=argparse.ArgumentParser();p.add_argument('--policy',required=True);a=p.parse_args()
bridge=PhaseOnnxBridge(a.policy);assert bridge.velocity_history_frames==10
buffer=HistoryBuffer(10,1);frames=[];rng=np.random.default_rng(264116);maximum=0.;input_error=0.
for step in range(100):
    obs=rng.normal(0,.03,57).astype(np.float32);obs[5]=-1.;obs[6:9]=[0.,.05,0.]
    frames.append(obs.copy());measured=bridge(obs,step*.02)
    indices=[max(0,step-i) for i in range(9,-1,-1)]
    manual=np.concatenate([frames[i] for i in indices]);actual=buffer.update(torch.from_numpy(obs[None])).numpy()[0]
    input_error=max(input_error,float(np.abs(manual-actual).max()))
    full=np.r_[manual[:-57],bridge.last_input[-76:]].astype(np.float32)
    input_error=max(input_error,float(np.abs(full-bridge.last_input).max()))
    expected=bridge.session.run(None,{'obs':full[None]})[0][0]
    maximum=max(maximum,float(np.abs(measured-expected).max()))
assert maximum==0. and input_error==0.,(maximum,input_error)
result={'manual_torch_input_max_error':input_error,'manual_numpy_output_max_error':maximum,'frames':10,'samples':100}
Path(a.policy).with_name('history_contract.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
