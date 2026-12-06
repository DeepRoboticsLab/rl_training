"""Isolate stop-command continuity and recovery-blend alignment."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import onnx
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112'),str(ROOT/'round60')]
from factory_phase_policy import FactoryPhaseActor,PhaseComposite
from s10_policy import load_baseline
from stop_policy import StopTransitionPolicy
from screen_rate import trial


if __name__=='__main__':
    torch.set_num_threads(2)
    cp=torch.load(ROOT/'runs/round109_eligible/candidate.pt',map_location='cpu',weights_only=False)
    low=FactoryPhaseActor();low.load_state_dict({k:v for k,v in cp['actor_state_dict'].items() if k.startswith('mlp.')})
    original=load_baseline(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx')
    out=ROOT/'results/round112_transition_screen';out.mkdir(parents=True,exist_ok=True)
    metadata={m.key:m.value for m in onnx.load(str(ROOT/'artifacts/round109_eligible/policy.onnx')).metadata_props}
    configurations=[(f'stop_l{int(leg*100):02d}_w{int(wheel)}',(.25,.35),leg,wheel)
        for leg in [.06,.1,.16] for wheel in [1.,2.,3.]]
    configurations += [(f'guard_{int(start*100)}_{int(stop*100)}',(start,stop),None,None)
        for start,stop in [(.20,.3),(.22,.3),(.24,.3),(.25,.3),(.22,.28),(.25,.28)]]
    policies=[]
    for tag,guard,leg,wheel in configurations:
        base=PhaseComposite(original,low,cp.get('forward_calibration'),guard,None,cp['eligibility_state_dict']).eval()
        model=base if leg is None else StopTransitionPolicy(base,leg,wheel).eval()
        for p in model.parameters():p.requires_grad_(False)
        directory=ROOT/'artifacts'/('round112_'+tag);directory.mkdir(parents=True,exist_ok=True)
        example=torch.zeros(1,76);example[:,5]=-1.;example[:,7]=.05;example[:,58]=1.
        torch.onnx.export(model,example,str(directory/'policy.onnx'),input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
        graph=onnx.load(str(directory/'policy.onnx'));onnx.helper.set_model_props(graph,metadata);onnx.save(graph,str(directory/'policy.onnx'))
        (directory/'change.json').write_text(json.dumps({'guard':guard,'stop_leg':leg,'stop_wheel':wheel}))
        policies.append((tag,str(directory/'policy.onnx')))
    rows=[]
    # Guard changes also need sustained nominal/load/push screening.
    tasks=[(tag,path,i,str(out)) for tag,path in policies for i in ([3] if tag.startswith('stop') else range(4))]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(trial,tasks):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('TRANSITION',row['tag'],row['scenario'],'fall',row['metrics']['fall_detected'],
                'mean',row['mean'],'std',row['std'],'load',row['metrics']['torque_squared_sum_physics_mean'],
                'legmax',row['leg_step_max'],'wheelmax',row['wheel_step_max'],'stop',row['stop_displacement_1s_m'],flush=True)
