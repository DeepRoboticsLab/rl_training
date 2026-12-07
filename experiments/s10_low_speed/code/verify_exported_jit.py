import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
import torch
root=Path(sys.argv[1]);torch.set_num_threads(2)
model=torch.jit.load(str(root/'policy_jit.pt'),map_location='cpu').eval()
rng=np.random.default_rng(943)
x=rng.normal(0.,.05,(512,76)).astype(np.float32);x[:,5]=-1.;x[:,57:59]=rng.uniform(0.,1.,(512,2))
x[:,6:9]=np.tile(np.array([[0.,0.,0.],[.05,0.,0.],[0.,.05,0.],[0.,0.,.05]],np.float32),(128,1))
with torch.inference_mode():
    cpu=model(torch.from_numpy(x)).numpy()
    cuda=model.to('cuda')(torch.from_numpy(x).to('cuda')).cpu().numpy()
error=float(np.max(np.abs(cpu-cuda)));assert error<2e-4,error
session=ort.InferenceSession(str(root/'policy.onnx'),providers=['CPUExecutionProvider'])
onnx_error=max(float(np.max(np.abs(session.run(['actions'],{'obs':x[i:i+1]})[0]-cpu[i:i+1]))) for i in range(128))
assert onnx_error<2e-4,onnx_error
result={'samples':512,'cuda_batch_max_abs_error':error,'onnx_cpu_max_abs_error':onnx_error,
        'jit_sha256':hashlib.sha256((root/'policy_jit.pt').read_bytes()).hexdigest()}
(root/'jit_device_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
