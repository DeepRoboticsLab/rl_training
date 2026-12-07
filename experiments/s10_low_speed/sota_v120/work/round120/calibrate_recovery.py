"""Continuous recovery transition calibration on exposed development cases."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import onnx
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'round114'),str(ROOT/'round112'),str(ROOT/'round60'),str(ROOT)]
from screen_models import run
from validate_final import cases
from screen_rate import SCHEDULE


if __name__=='__main__':
    base=onnx.load(str(ROOT/'artifacts/round118_selected/policy.onnx'))
    scenarios=[]
    for axis,command in [('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]:
        for name,physics in cases(270000,0):scenarios.append((axis+'_'+name,command,physics,60.,None))
    for name,axis,offset,seed in [('Yweak','y',290000,337002),('Ynew','y',330000,377048),
        ('Yprior','y',280000,327045),('yawprior','yaw',260000,307020),
        ('yawweak','yaw',290000,337002),('yawnew','yaw',340000,387005)]:
        count=100 if offset in [280000,330000] else 30
        physics=dict(cases(offset,count))['unseen_'+str(seed)]
        scenarios.append((name+'_'+str(seed),[0.,.05,0.] if axis=='y' else [0.,0.,.05],physics,60.,None))
    for seed in [264002,264004]:
        physics={'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
            'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
        scenarios.append(('switch_'+str(seed),[0.,.05,0.],physics,140.,SCHEDULE))
    out=ROOT/'results/round120_calibration';out.mkdir(exist_ok=True,parents=True);tasks=[];models=[]
    for yt in [.24,.27,.30]:
        for rt in [.18,.22,.26]:
            tag=f'round120_y{int(yt*100)}_r{int(rt*100)}';folder=ROOT/'artifacts'/tag;folder.mkdir(exist_ok=True,parents=True)
            graph=copy.deepcopy(base);metadata={p.key:p.value for p in graph.metadata_props}
            metadata.update(recovery_trigger_tilt=str(yt),recovery_settle_tilt=str(yt-.08),
                recovery_yaw_trigger_tilt=str(rt),recovery_yaw_settle_tilt=str(rt-.08),
                recovery_raw_blend_margin='.08',recovery_soft_blend_start='.08',recovery_soft_blend_stop='.1',
                unpublished_continuation=tag,recovery_transition='continuous measured raw/filtered tilt fading before recovery; no output rate limiter')
            onnx.helper.set_model_props(graph,metadata);path=folder/'policy.onnx';onnx.save(graph,str(path))
            models.append({'tag':tag,'Y_trigger':yt,'yaw_trigger':rt,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            tasks.extend([(tag,str(path),name,command,physics,duration,schedule,str(out))
                for name,command,physics,duration,schedule in scenarios])
    (out/'conditions.json').write_text(json.dumps({'development_only':True,'models':models,'cases':scenarios,
        'neural_weights_unchanged_from':'round118_selected','publication_hold':True},indent=2))
    rows=[]
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(run,task) for task in tasks]):
            row=future.result();rows.append(row);(out/(row['tag']+'_'+row['scenario']+'.json')).write_text(json.dumps(row,indent=2))
            (out/'metrics.json').write_text(json.dumps(rows,indent=2))
            if row['metrics']['fall_detected'] or len(rows)%15==0:
                print('RECOVERY_SCREEN',len(rows),'/',len(tasks),row['tag'],row['scenario'],'fall',row['metrics']['fall_detected'],flush=True)
    ranking=[]
    for model in models:
        group=[r for r in rows if r['tag']==model['tag']];regular=[r for r in group if r['schedule'] is None]
        failures=[r['scenario'] for r in group if r['metrics']['fall_detected']]
        response=all(r['engineering_response_above_001'] for r in regular)
        score=np.mean([((r['requested_axis_mean']-.05)/.03)**2+
            (r['steady_std'][int(np.argmax(r['command']))]/(.085 if r['command'][1] else .12))**2+
            .3*r['metrics']['torque_squared_sum_physics_mean']/100. for r in regular])
        ranking.append({**model,'failures':failures,'all_response_above_001':response,'score':float(score),
            'min_Y_mean':min(r['steady_mean'][1] for r in regular if r['command'][1]),
            'min_yaw_mean':min(r['steady_mean'][2] for r in regular if r['command'][2])})
    ranking.sort(key=lambda r:(len(r['failures']),not r['all_response_above_001'],r['score']))
    (out/'ranking.json').write_text(json.dumps(ranking,indent=2));print('RECOVERY_RANKING',json.dumps(ranking),flush=True)
