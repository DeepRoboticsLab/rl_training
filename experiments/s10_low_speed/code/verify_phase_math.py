"""Math/parity checks for scalar, parallel-search and export policy paths."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from s10_policy import load_baseline
from s10_phase_torch import PhaseLateralPolicy
from s10_phase_gait import reference_numpy

p=argparse.ArgumentParser();p.add_argument('--parameters',required=True);p.add_argument('--output',required=True)
p.add_argument('--trajectory')
args=p.parse_args();root=Path(__file__).resolve().parent
parameters=json.loads(Path(args.parameters).read_text())['parameters']
base=load_baseline(root.parent/'model/original_policy.onnx')
trajectory=json.loads(Path(args.trajectory).read_text())['trajectory'] if args.trajectory else {}
scalar=PhaseLateralPolicy(base,parameters,**trajectory).eval()
batch=PhaseLateralPolicy(base,parameters,**trajectory).eval()
rng=np.random.default_rng(7103)
inputs=rng.normal(0.,.05,(500,60)).astype(np.float32)
inputs[:,5]=-1.;inputs[:,6:9]=[0.,.05,0.]
inputs[:,57:59]=rng.uniform(0.,1.,(500,2));inputs[:,59]=rng.uniform(-.2,.2,500)
batch.parameters_gait=torch.tensor(parameters).float().expand(500,-1)
with torch.inference_mode():
    actual=scalar(torch.from_numpy(inputs)).numpy()
    parallel=batch(torch.from_numpy(inputs)).numpy()
    original=base(torch.from_numpy(inputs[:,:57])).numpy()
expected=[]
smooth=np.array([parameters[17] if len(parameters)>17 else 1.]*12+
                [parameters[19] if len(parameters)>19 else (parameters[17] if len(parameters)>17 else 1.)]*4)
for i,x in enumerate(inputs):
    ref=reference_numpy(x[:57],x[57],parameters,x[59],**trajectory)
    ref[12:]+=parameters[11]*original[i,12:]
    ref=x[41:57]+smooth*(ref-x[41:57])
    expected.append(original[i]+x[58]*(ref-original[i]))
numpy_error=float(np.max(np.abs(actual-np.array(expected))))
batch_error=float(np.max(np.abs(actual-parallel)))
outside=inputs.copy();outside[:,6:9]=rng.uniform(-1.,1.,(500,3))
outside[::3,6:9]=0.;outside[1::3,6:9]=[0.,-.05,0.]
with torch.inference_mode():
    preserved=float((scalar(torch.from_numpy(outside))-base(torch.from_numpy(outside[:,:57]))).abs().max())
assert numpy_error<1e-4,numpy_error
assert batch_error<1e-4,batch_error
assert preserved==0.,preserved
report={'samples':500,'numpy_torch_max_abs_error':numpy_error,
        'parallel_scalar_max_abs_error':batch_error,'protected_region_max_abs_error':preserved}
Path(args.output).write_text(json.dumps(report,indent=2));print(json.dumps(report))
