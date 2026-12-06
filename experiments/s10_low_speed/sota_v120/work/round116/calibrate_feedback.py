"""Small, explicit sim-to-sim feedback-gain calibration; development data only."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import hashlib
import json
from pathlib import Path
import multiprocessing as mp
import subprocess
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'round114'),str(ROOT/'round112'),str(ROOT/'round60'),str(ROOT)]
from screen_models import run
from validate_final import cases
from screen_rate import SCHEDULE


def tag_for(gx,gy):
    number=lambda x:('m' if x<0 else 'p')+str(int(abs(x)*10))
    return 'round118_x'+number(gx)+'_y'+number(gy)


if __name__=='__main__':
    torch.set_num_threads(2)
    cp=torch.load(ROOT/'runs/round117_velocity_error/model_259.pt',map_location='cpu',weights_only=False)
    cp['lateral_only_velocity_feedback']=True;cp['deployment_metadata']['lateral_only_velocity_feedback']='1'
    directory=ROOT/'runs/round118_y_only_base';directory.mkdir(exist_ok=True,parents=True);torch.save(cp,directory/'candidate.pt')
    subprocess.run([sys.executable,str(ROOT/'round116/export_history.py'),'--checkpoint',str(directory/'candidate.pt'),
        '--tag','round118_y_only_base'],check=True)
    base=onnx.load(str(ROOT/'artifacts/round118_y_only_base/policy.onnx'))
    matching=[i for i,w in enumerate(base.graph.initializer) if list(w.dims)==[512,84]];assert len(matching)==1
    index=matching[0];weight=numpy_helper.to_array(base.graph.initializer[index]).copy()
    conditions=[]
    for axis,command in [('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]:
        for name,physics in cases(270000,0):conditions.append((axis+'_'+name,command,physics,60.,None))
    physics=dict(cases(290000,30))['unseen_337002'];conditions.append(('y_exposed_unseen_337002',[0.,.05,0.],physics,60.,None))
    for seed in [264002,264004]:
        physics={'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
            'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
        conditions.append(('switch_known_'+str(seed),[0.,.05,0.],physics,140.,SCHEDULE))
    out=ROOT/'results/round118_calibration';out.mkdir(exist_ok=True,parents=True);models=[];tasks=[]
    for gx in [-1.,0.,1.,2.]:
        for gy in [-2.,-1.,0.,.5,1.,2.]:
            tag=tag_for(gx,gy);folder=ROOT/'artifacts'/tag;folder.mkdir(exist_ok=True,parents=True)
            graph=copy.deepcopy(base);changed=weight.copy();changed[:,82]*=gx;changed[:,83]*=gy
            graph.graph.initializer[index].CopyFrom(numpy_helper.from_array(changed,graph.graph.initializer[index].name))
            metadata={v.key:v.value for v in graph.metadata_props};metadata.update(adapter_gain_xy=json.dumps([gx,gy]),unpublished_continuation=tag)
            onnx.helper.set_model_props(graph,metadata);onnx.checker.check_model(graph);path=folder/'policy.onnx';onnx.save(graph,str(path))
            models.append({'tag':tag,'gain':[gx,gy],'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            tasks.extend([(tag,str(path),name,command,physics,duration,schedule,str(out))
                for name,command,physics,duration,schedule in conditions])
    (out/'conditions.json').write_text(json.dumps({'development_only':True,'models':models,'cases':conditions,
        'native_backbone_frozen':True,'velocity_feedback_only_for_positive_Y':True,'publication_hold':True},indent=2))
    rows=[]
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(run,task) for task in tasks]):
            row=future.result();rows.append(row);(out/(row['tag']+'_'+row['scenario']+'.json')).write_text(json.dumps(row,indent=2))
            (out/'metrics.json').write_text(json.dumps(rows,indent=2))
            if row['metrics']['fall_detected'] or len(rows)%20==0:print('GAIN_SCREEN',len(rows),'/',len(tasks),row['tag'],row['scenario'],'fall',row['metrics']['fall_detected'],flush=True)
    ranking=[]
    for model in models:
        group=[r for r in rows if r['tag']==model['tag']];ys=[r for r in group if r['scenario'].startswith('y_')]
        failures=[r['scenario'] for r in group if r['metrics']['fall_detected']]
        response=all(r['steady_mean'][1]>.01 for r in ys)
        value=np.mean([(r['steady_std'][1]/.085)**2+(abs(r['steady_mean'][0])/.004)**2+
            r['metrics']['torque_squared_sum_physics_mean']/100. for r in ys])
        ranking.append({**model,'failures':failures,'all_Y_engineering_response':response,'score':float(value),
            'mean_Y_std':float(np.mean([r['steady_std'][1] for r in ys])),
            'mean_abs_X_drift':float(np.mean([abs(r['steady_mean'][0]) for r in ys])),
            'mean_torque2':float(np.mean([r['metrics']['torque_squared_sum_physics_mean'] for r in ys]))})
    ranking.sort(key=lambda r:(len(r['failures']),not r['all_Y_engineering_response'],r['score']))
    (out/'ranking.json').write_text(json.dumps(ranking,indent=2));print('GAIN_RANKING',json.dumps(ranking[:6]),flush=True)
