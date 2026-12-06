import json
from pathlib import Path
import shutil
import torch
import onnx
ROOT=Path(__file__).resolve().parent.parent
tag='round113_filtered_lateral';out=ROOT/'artifacts'/tag;out.mkdir(exist_ok=True,parents=True)
source=ROOT/'artifacts/round112_f05_10/policy.onnx';model=onnx.load(str(source))
metadata={m.key:m.value for m in model.metadata_props};metadata.update(unpublished_continuation=tag,
    filtered_recovery_contract='SDK76 unchanged; sustained-tilt filter only in lateral mode; requires included SDK runner')
onnx.helper.set_model_props(model,metadata);onnx.checker.check_model(model);onnx.save(model,str(out/'policy.onnx'))
shutil.copy2(ROOT/'artifacts/round112_rl300_lateral/policy_jit.pt',out/'policy_jit.pt')
cp=torch.load(ROOT/'runs/round112_rl300_lateral/candidate.pt',map_location='cpu',weights_only=False)
cp.update(deployment_metadata=metadata,recovery_profile='filtered_lateral',publication_hold=True)
run=ROOT/'runs'/tag;run.mkdir(exist_ok=True,parents=True);torch.save(cp,run/'candidate.pt')
(out/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2))
(out/'verification.json').write_text((ROOT/'artifacts/round112_rl300_lateral/verification.json').read_text())
print('FILTERED_PREPARED',tag,flush=True)
