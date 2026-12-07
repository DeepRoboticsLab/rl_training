"""Freeze the stable full-budget smoothing candidate before new holdout data."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
tag='round114_smooth199';path=ROOT/'artifacts'/tag/'policy.onnx'
development=json.loads((ROOT/'results/round114_screen/metrics.json').read_text())
stress=json.loads((ROOT/'results/round114_stress/metrics.json').read_text())
rows=[r for r in development if r['tag']==tag];hard=[r for r in stress if r['tag']==tag]
assert len(rows)==20 and len(hard)==13
assert not any(r['metrics']['fall_detected'] for r in rows+hard)
assert all(r.get('engineering_response_above_001',True) for r in rows)
receipt={'selected_tag':tag,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
    'stage':'frozen for independent validation, not selected for release',
    'selected_before_new_holdout':True,'development_cases':20,'exposed_switch_cases':13,
    'selection_reason':'Full-budget paper-inspired smoothing passed all33 development/stress cases. Lowest leg-target P99 among the three candidates passing all33 (initial, coverage50, smooth199).',
    'rejected_full_budget_variants':{'coverage199':'New switch failure264004','combined199':'New switch failure264002'},
    'post_training_interpolation':'Three fixed ratios evaluated as separate development trials; no joint improvement sufficient to prefer over this stable full-budget model.',
    'remaining_development_tradeoffs':['No uniform individual-motor RMS improvement','Y standard deviation and absolute X drift are not uniformly better than v110','Yaw translation drift remains'],
    'y_holdout_seeds':[327001,327100],'axes_holdout_seeds':[337001,337030],
    'long_dynamics_seed':327203,'publication_hold':True,'official_acceptance':False,'temperature_observed':False}
(ROOT/'round114/selected_candidate.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
