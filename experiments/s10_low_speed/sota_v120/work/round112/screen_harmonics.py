"""Continue native v110 weights with reduced high phase harmonics.

The sensor feedback columns, factory branch and eligibility guard stay intact.
This is a low dimensional weight refinement, not an output rate limiter.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112')]
from screen_rate import trial

VARIANTS={
    'h34_090':[1,1,.9,.9], 'h34_075':[1,1,.75,.75],
    'h34_050':[1,1,.5,.5], 'h34_025':[1,1,.25,.25],
    'h234_090':[1,.9,.9,.9], 'h234_075':[1,.75,.75,.75],
    'h234_050':[1,.5,.5,.5], 'hall_095':[.95]*4,
    'hall_090':[.9]*4, 'hall_085':[.85]*4,
    'hroll_015':[float(np.cos(2*np.pi*k*.015)**2) for k in range(1,5)],
    'hroll_025':[float(np.cos(2*np.pi*k*.025)**2) for k in range(1,5)],
}

if __name__=='__main__':
    out=ROOT/'results/round112_harmonic_screen';out.mkdir(parents=True,exist_ok=True)
    policies=[]
    for tag,gains in VARIANTS.items():
        model=onnx.load(str(ROOT/'artifacts/round109_eligible/policy.onnx'))
        weight=next(v for v in model.graph.initializer if v.name=='low.mlp.0.weight')
        w=numpy_helper.to_array(weight).copy()
        for k,g in enumerate(gains):w[:,57+2*k:59+2*k]*=g
        weight.CopyFrom(numpy_helper.from_array(w,weight.name))
        directory=ROOT/'artifacts'/('round112_'+tag);directory.mkdir(parents=True,exist_ok=True)
        onnx.save(model,str(directory/'policy.onnx'))
        (directory/'change.json').write_text(json.dumps({'gains':gains,'parent':'round109_eligible','publication':'hold'}))
        policies.append((tag,str(directory/'policy.onnx')))
    rows=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for row in pool.map(trial,[(tag,path,i,str(out)) for tag,path in policies for i in range(4)]):
            rows.append(row);(out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('HARMONIC',row['tag'],row['scenario'],'fall',row['metrics']['fall_detected'],
                'mean',row['mean'],'std',row['std'],'load',row['metrics']['torque_squared_sum_physics_mean'],
                'leg99',row['leg_step_p99'],'wheel99',row['wheel_step_p99'],flush=True)
