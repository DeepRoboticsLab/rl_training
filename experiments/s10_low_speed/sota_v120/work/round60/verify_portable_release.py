"""Check exact portable replay in an isolated CPU-only environment."""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
release=ROOT/'S10_Task1_FactoryFinetune_v110'
recorded=ROOT/'results/round110_final_y/eligible109_load3kg.npy'
replayed=ROOT/'results/round111_minimal_cpu/factory_finetune_y.npy'
error=float(np.max(np.abs(np.load(recorded)-np.load(replayed))))
assert error<1.e-8,error
original_sha=hashlib.sha256((release/'model/policy.onnx').read_bytes()).hexdigest()
export_sha=hashlib.sha256((ROOT/'results/round111_portable_export/policy.onnx').read_bytes()).hexdigest()
assert original_sha==export_sha
assert importlib.util.find_spec('torch') is None
assert importlib.util.find_spec('isaaclab') is None
rows=json.loads((ROOT/'results/round111_minimal_cpu/metrics.json').read_text())
assert all(not r['metrics']['fall_detected'] for r in rows)
for row in rows:
    if row['tag']=='factory_finetune':assert row['steady_mean'][['x','y','yaw'].index(row['axis'])]>.01
report={'cpu_only_no_torch_or_isaac':True,'three_axes_60s_3kg_no_fall':True,
    'loaded_y_trace_max_abs_error_against_frozen_test':error,'reexport_byte_identical':True,
    'model_sha256':original_sha,'reproduced_cases':[{k:r[k] for k in ['tag','axis','steady_mean','steady_std']} for r in rows]}
out=ROOT/'results/round111_portable_qa';out.mkdir(parents=True,exist_ok=True)
(out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
