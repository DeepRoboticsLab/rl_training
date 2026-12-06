"""Check independent Python/torch history adapters against manual indexing."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from phase_onnx_bridge import PhaseOnnxBridge
from factory_history_policy import history_for_model
p=argparse.ArgumentParser();p.add_argument('--policy',required=True);a=p.parse_args()
bridge=PhaseOnnxBridge(a.policy);buffer=history_for_model(a.policy)
rng=np.random.default_rng(18301);frames=[];maximum=0.;input_error=0.
for step in range(60):
    obs=rng.normal(0,.03,57).astype(np.float32);obs[5]=-1.;obs[6:9]=[0.,.05,0.]
    frames.append(obs)
    indices=[max(0,step-i*bridge.history_stride) for i in range(bridge.history_frames-1,-1,-1)]
    manual=np.concatenate([frames[i] for i in indices])
    measured=bridge(obs,step*.02)
    actual=buffer.update(torch.from_numpy(obs[None])).numpy()[0]
    input_error=max(input_error,float(np.max(np.abs(actual-manual))))
    expected=bridge.session.run(None,{'obs':manual[None]})[0][0]
    maximum=max(maximum,float(np.max(np.abs(measured-expected))))
assert maximum==0. and input_error==0.,(maximum,input_error)
out=Path(a.policy).with_name('history_contract.json')
out.write_text(json.dumps({'frames':bridge.history_frames,'stride':bridge.history_stride,
    'manual_torch_input_max_error':input_error,'manual_numpy_output_max_error':maximum,'steps':60},indent=2))
print('HISTORY_CONTRACT_PASS',out)
