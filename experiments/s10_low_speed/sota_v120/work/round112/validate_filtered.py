"""Candidate-only rerun; immutable factory/v110 reference records are reused."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from recovery_bridge import RecoveryBridge
import cpu_eval
import round60.validate_transitions as dynamics
cpu_eval.PhaseOnnxBridge=RecoveryBridge;dynamics.PhaseOnnxBridge=RecoveryBridge
POLICY=str(ROOT/'artifacts/round113_filtered_lateral/policy.onnx')


if __name__=='__main__':
    old=ROOT/'results/round112_final';out=ROOT/'results/round113_final';out.mkdir(exist_ok=True,parents=True)
    references={}
    for folder in ['y','axes']:
        source=old/folder;target=out/folder;target.mkdir(exist_ok=True)
        conditions=json.loads((source/'conditions.json').read_text());(target/'conditions.json').write_text(json.dumps(conditions,indent=2))
        previous=json.loads((source/'metrics.json').read_text())
        reference=[r for r in previous if r['tag']!='candidate'];references[folder]=hashlib.sha256((source/'metrics.json').read_bytes()).hexdigest()
        axes=[('y',[0.,.05,0.])] if folder=='y' else [('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]
        tasks=[('candidate',POLICY,row['name'] if folder=='y' else axis+'_'+row['name'],row['physics'],60.,str(target),command)
            for axis,command in axes for row in conditions['scenarios']]
        rows=[]
        with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
            for row in pool.map(cpu_eval.trial,tasks):
                rows.append(row);(target/'metrics.json').write_text(json.dumps(rows+reference,indent=2))
                if len(rows)%20==0:print('FILTERED_PROGRESS',folder,len(rows),'/',len(tasks),flush=True)
        print('FILTERED_GROUP',folder,'falls',[r['scenario'] for r in rows if r['metrics']['fall_detected']],flush=True)
    source=old/'dynamics';target=out/'dynamics';target.mkdir(exist_ok=True)
    previous=json.loads((source/'metrics.json').read_text());reference=[r for r in previous if not r['name'].startswith('candidate')]
    tasks=[(r['name'],POLICY,r['metrics']['command'],r['duration'],r['physics'],r['timestep'],r['schedule'],str(target))
        for r in previous if r['name'].startswith('candidate')]
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(dynamics.run,tasks):
            rows.append(r);(target/'metrics.json').write_text(json.dumps(rows+reference,indent=2))
            print('FILTERED_DYNAMICS',r['name'],'fall',r['metrics']['fall_detected'],'time',r['metrics']['first_fall_time_s'],flush=True)
    (out/'reference_provenance.json').write_text(json.dumps({'source_root':'results/round112_final',
        'factory_and_v110_reference_files_sha256':references,'conditions_identical':True,
        'only_candidate_runtime_changed':'optional lateral-only IMU filtered recovery; physical simulation unchanged'},indent=2))
