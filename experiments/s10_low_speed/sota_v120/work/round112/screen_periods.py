"""Small gait-period calibration after conservative native-weight refinement."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import shutil
import numpy as np
import onnx
import torch
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from screen_weight_blends import run
from validate_weights import scenarios

if __name__=='__main__':
    out=ROOT/'results/round113_period_screen';out.mkdir(exist_ok=True,parents=True)
    source=ROOT/'artifacts/round113_blend075';policies=[]
    for scale in [.96,1.,1.04,1.08]:
        tag=f'round113_period{int(round(scale*100)):03d}'
        model=onnx.load(str(source/'policy.onnx'));metadata={m.key:m.value for m in model.metadata_props}
        metadata.update(phase_period_s=str(float(metadata['phase_period_s'])*scale),
            continuation_period_scale=str(scale),unpublished_continuation=tag)
        onnx.helper.set_model_props(model,metadata);directory=ROOT/'artifacts'/tag;directory.mkdir(exist_ok=True,parents=True)
        onnx.save(model,str(directory/'policy.onnx'));shutil.copy2(source/'policy_jit.pt',directory/'policy_jit.pt')
        cp=torch.load(ROOT/'runs/round113_blend075/candidate.pt',map_location='cpu',weights_only=False)
        cp.update(deployment_metadata=metadata,continuation_period_scale=scale)
        runfolder=ROOT/'runs'/tag;runfolder.mkdir(exist_ok=True,parents=True);torch.save(cp,runfolder/'candidate.pt')
        phase=json.loads((ROOT/'artifacts/phase_v59_full/phase_parameters.json').read_text());phase['parameters'][3]=float(metadata['phase_period_s'])
        (directory/'phase_parameters.json').write_text(json.dumps(phase,indent=2))
        (directory/'deployment_metadata.json').write_text(json.dumps(metadata,indent=2))
        verification=json.loads((source/'verification.json').read_text());verification.update(sha256=hashlib.sha256((directory/'policy.onnx').read_bytes()).hexdigest(),
            numerical_verification_inherited_from=str(source),period_scale=scale)
        (directory/'verification.json').write_text(json.dumps(verification,indent=2));policies.append((tag,str(directory/'policy.onnx')))
    tasks=[]
    for tag,path in policies:
        tasks.extend((tag,path,'regular',name,physics,str(out)) for name,physics in scenarios())
        tasks.extend((tag,path,kind,str(seed),None,str(out)) for kind,seed in [('long',267203),('switch',262003),('switch',264001),('switch',264006)])
    rows=[]
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        for r in pool.map(run,tasks):
            rows.append(r);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
    summary={}
    for tag,_ in policies:
        regular=[r for r in rows if r['tag']==tag and 'steady_mean' in r]
        dynamic=[r for r in rows if r['tag']==tag and 'steady_mean' not in r]
        means=np.array([r['steady_mean'] for r in regular]);std=np.array([r['steady_std'] for r in regular])
        rms=np.array([r['metrics']['joint_torque_physics_rms_nm'] for r in regular])
        summary[tag]={'n':len(regular),'regular_falls':[r['scenario'] for r in regular if r['metrics']['fall_detected']],
            'mean_y':float(means[:,1].mean()),'min_y':float(means[:,1].min()),'abs_x_drift':float(abs(means[:,0]).mean()),
            'y_std':float(std[:,1].mean()),'torque2':float(np.square(rms).sum(1).mean()),
            'dynamic_falls':[(r['scenario'],r['metrics']['first_fall_time_s']) for r in dynamic if r['metrics']['fall_detected']],
            'long_mean_y':next(r['mean'][1] for r in dynamic if r['scenario'].startswith('long'))}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('PERIOD_SCREEN',json.dumps(summary),flush=True)
