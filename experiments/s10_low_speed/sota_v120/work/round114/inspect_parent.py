from pathlib import Path
import json
import onnx
ROOT=Path(__file__).resolve().parent.parent
for name in ['round109_eligible','phase_v59_full','round113_period100']:
    m=onnx.load(str(ROOT/'artifacts'/name/'policy.onnx'))
    props={p.key:p.value for p in m.metadata_props}
    print(name,json.dumps(props),flush=True)
