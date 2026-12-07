"""Compare every official-terrain case and exact initial physical conditions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
reference=json.loads((ROOT/'results/round96_native_terrain/matrix.json').read_text())['original']
old=json.loads((ROOT/'results/round109_eligible_matrix/matrix.json').read_text())['candidate']
result={'primary_baseline':{k:sum(r[k] for r in reference['cases']) for k in ['crossed','finished','failed']},
    'official_acceptance':False,'models':{}}
for tag in sys.argv[1:]:
    path=ROOT/'results'/(tag+'_matrix')/'matrix.json'
    if not path.exists():continue
    obj=json.loads(path.read_text())['candidate'];cases=obj['cases'];original=reference['cases']
    assert obj['initial_hashes']==reference['initial_hashes']
    assert len(cases)==len(original)==300
    keys=['terrain','difficulty','command','payload_kg','friction']
    assert all(all(a[k]==b[k] for k in keys) for a,b in zip(cases,original))
    result['models'][tag]={'n':300,'same_physical_hashes':True,
        **{k:sum(r[k] for r in cases) for k in ['crossed','finished','failed']},
        'lost_factory_crossings':[i for i,(a,b) in enumerate(zip(original,cases)) if a['crossed'] and not b['crossed']],
        'lost_v110_crossings':[i for i,(a,b) in enumerate(zip(old['cases'],cases)) if a['crossed'] and not b['crossed']],
        'new_failures_vs_factory':[i for i,(a,b) in enumerate(zip(original,cases)) if not a['failed'] and b['failed']],
        'new_failures_vs_v110':[i for i,(a,b) in enumerate(zip(old['cases'],cases)) if not a['failed'] and b['failed']]}
(ROOT/'round114/matrix_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
