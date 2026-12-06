"""Reuse identical immutable reference runs, with hashes and original raw paths."""
import hashlib
import json
from pathlib import Path
import shutil
import argparse
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--output',default='round116_screen');a=p.parse_args()
source=ROOT/'results/round115_screen';out=ROOT/'results'/a.output;out.mkdir(exist_ok=True,parents=True)
records=[]
for tag in ['original','v110','v113','round114_smooth199','round115_motion319']:
    for path in source.glob(tag+'_*.json'):
        row=json.loads(path.read_text());assert row['tag']==tag
        target=out/path.name
        if target.exists():assert target.read_bytes()==path.read_bytes()
        else:shutil.copy2(path,target)
        raw=path.with_suffix('.npz');assert raw.exists()
        records.append({'copied_receipt':target.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'original_receipt':str(path.relative_to(ROOT)),'original_raw_trace':str(raw.relative_to(ROOT)),
            'raw_sha256':hashlib.sha256(raw.read_bytes()).hexdigest()})
manifest={'reason':'Exact same23 development conditions, simulator physics, baseline models and deterministic seeds. Optional label callback is disabled; old57/76 adapter paths were separately regressed.',
    'source_conditions_sha256':hashlib.sha256((source/'conditions.json').read_bytes()).hexdigest(),
    'reference_runs_not_rerun':True,'records':records}
(out/'reused_reference_provenance.json').write_text(json.dumps(manifest,indent=2));print('REFERENCES_REUSED',len(records))
