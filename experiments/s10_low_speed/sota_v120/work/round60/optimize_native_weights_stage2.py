"""Refine final native model with separate roll/pitch feedback and gravity gains."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import optimize_native_weights as search
ROOT=Path(__file__).resolve().parent.parent
search.SOURCE=ROOT/'artifacts/round89_1079/policy.onnx';search.DURATION=60.


def modify_arrays(weight,bias,output_bias,p):
    common,roll,pitch,yaw,phase,heading,gravity_roll,gravity_pitch,command_y=p
    weight=weight.copy();bias=bias.copy();output_bias=output_bias.copy()
    bias+=(1.-phase)*weight[:,[58,60,62,64]].sum(-1)
    weight[:,0]*=roll;weight[:,1]*=pitch;weight[:,2]*=yaw
    weight[:,4]*=gravity_roll;weight[:,3]*=gravity_pitch;weight[:,7]*=command_y
    weight[:,57:65]*=phase;weight[:,65]*=heading;output_bias[12:]+=common
    return weight,bias,output_bias


def trial(p):
    search.modify_arrays=modify_arrays
    row=search.trial(p)
    for name,outcome in zip(['nominal','load3kg','push3kg'],row['outcomes']):
        previous=search.references()[name]['steady_std'][1]
        # Enforce no worsening in any scenario, not just aggregate improvement.
        if outcome['std'][1]>previous*1.005:outcome['cost']+=80.
    costs=[r['cost'] for r in row['outcomes']]
    row['cost']=float(.5*np.mean(costs)+.5*max(costs));return row


if __name__=='__main__':
    out=ROOT/'runs/round95_native_refine';out.mkdir(parents=True,exist_ok=True)
    lower=np.array([-.015,.6,.6,.8,.92,.9,.8,.8,.8]);upper=np.array([.01,1.8,1.4,1.4,1.08,1.3,1.4,1.2,1.5])
    initial=np.array([0.,1.,1.,1.,1.,1.,1.,1.,1.]);mean=(initial-lower)/(upper-lower)
    sigma=np.full(9,.12);rng=np.random.default_rng(19501);best=None;history=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(14):
            vectors=np.clip(rng.normal(mean,sigma,(32,9)),0.,1.);vectors[0]=mean
            if best:vectors[1]=(np.array(best['parameters'])-lower)/(upper-lower)
            results=list(pool.map(trial,[lower+v*(upper-lower) for v in vectors]))
            order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:6]]
            mean=.3*mean+.7*elite.mean(0);sigma=np.maximum(.012,.3*sigma+.7*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best':best});(out/'history.json').write_text(json.dumps(history,indent=2))
            print('REFINE',generation,best['cost'],'p',best['parameters'],'mean',[r['mean'] for r in best['outcomes']],
                  'std',[r['std'] for r in best['outcomes']],'heat',[r['torque2_ratio_v59'] for r in best['outcomes']],flush=True)
