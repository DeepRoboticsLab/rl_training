"""Check every crossing/failure and all physical hashes, not aggregate counts."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
reference=json.loads((ROOT/'results/round96_native_terrain/matrix.json').read_text())
v110=json.loads((ROOT/'results/round109_eligible_matrix/matrix.json').read_text())['candidate']
report={}
for tag in sys.argv[1:]:
    path=ROOT/'results'/(tag+'_matrix')/'matrix.json'
    if not path.exists():continue
    candidate=json.loads(path.read_text())['candidate']
    assert candidate['initial_hashes']==reference['original']['initial_hashes']
    cases=candidate['cases'];original=reference['original']['cases'];old=v110['cases']
    keys=['terrain','difficulty','command','payload_kg','friction']
    assert all(all(a[k]==b[k] for k in keys) for a,b in zip(cases,original))
    result={'cases':len(cases),'same_physical_hashes':True,
        **{k:sum(r[k] for r in cases) for k in ['crossed','finished','failed']},
        'lost_original_crossings':[i for i,(a,b) in enumerate(zip(original,cases)) if a['crossed'] and not b['crossed']],
        'lost_v110_crossings':[i for i,(a,b) in enumerate(zip(old,cases)) if a['crossed'] and not b['crossed']],
        'new_failures_vs_original':[i for i,(a,b) in enumerate(zip(original,cases)) if not a['failed'] and b['failed']],
        'new_failures_vs_v110':[i for i,(a,b) in enumerate(zip(old,cases)) if not a['failed'] and b['failed']]}
    report[tag]=result
out=ROOT/'results/round112_audit';out.mkdir(exist_ok=True,parents=True)
(out/'matrix_comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
