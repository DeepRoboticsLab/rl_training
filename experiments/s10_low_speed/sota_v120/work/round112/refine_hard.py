"""Refine hard per-motor cases; old holdouts become named training cases."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
import refine_weights as core
from validate_weights import scenarios

ROOT=Path(__file__).resolve().parent.parent
core.SOURCE=ROOT/'artifacts/round112_base_g24/policy.onnx'
core.DURATION=60.
core.SCENARIOS=core.SCENARIOS[:3]+[p for n,p in scenarios() if n.startswith('regression_')]
core.SCENARIOS += [{'seed':seed,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.],
    'pushes':[[12.,.12,30.,30.,3.],[27.,.12,-30.,-30.,-3.],[43.,.12,30.,-30.,3.]]}
    for seed in [262003,262005]]


def trial(p):
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(core.modified_model(p).SerializeToString(),sess_options=options,providers=['CPUExecutionProvider'])
    outcomes=[]
    for i,physics in enumerate(core.SCENARIOS):
        actor=core.PhaseOnnxBridge(core.SOURCE);actor.session=session
        r=core.rollout(actor,physics);ref=core.reference('v110',i);v59=core.reference('v59',i)
        rms=np.array(r['metrics']['joint_torque_physics_rms_nm']);old=np.array(v59['metrics']['joint_torque_physics_rms_nm'])
        current=np.array(ref['metrics']['joint_torque_physics_rms_nm'])
        excess=np.maximum(rms-old,0.);v=np.array(r['mean']);std=np.array(r['std'])
        load_ratio=float(np.square(rms).sum()/np.square(current).sum())
        cost=5.*((v[1]-.05)/.012)**2+7.*(v[0]/.003)**2+1.*(v[2]/.004)**2
        cost+=6.*(std[1]/ref['std'][1])**2+2.*r['reverse']
        cost+=20.*np.square(excess).sum()+40.*excess.max()**2
        cost+=3.*load_ratio+100.*max(0.,load_ratio-1.02)**2
        cost+=2.*(r['leg99']/ref['leg99'])**2+(r['wheel99']/ref['wheel99'])**2
        cost+=10000.*r['metrics']['fall_detected']+500.*(v[1]<.03)
        cost+=200.*max(0.,std[1]/ref['std'][1]-1.02)**2
        r.update(cost=float(cost),max_joint_increase_v59_nm=float(excess.max()),
            max_joint_increase_v110_nm=float((rms-current).max()),load_ratio_v110=load_ratio)
        outcomes.append(r)
    costs=[r['cost'] for r in outcomes]
    return {'parameters':list(p),'cost':float(.5*np.mean(costs)+.5*max(costs)),'outcomes':outcomes}


if __name__=='__main__':
    out=ROOT/'runs/round112_hard_refinement';out.mkdir(parents=True,exist_ok=True)
    (out/'training_conditions.json').write_text(json.dumps(core.SCENARIOS,indent=2))
    anchor=np.r_[json.loads((ROOT/'runs/round112_weight_refinement/best.json').read_text())['parameters'],0.]
    mean=anchor.copy();sigma=np.r_[np.full(4,.025),np.full(4,.012),np.full(4,.018),.002]
    lower=np.r_[np.full(4,-.16),np.full(4,-.08),np.full(4,.85),-.012]
    upper=np.r_[np.full(4,.16),np.full(4,.08),np.full(4,1.06),.012]
    rng=np.random.default_rng(264112);best=None;history=[];start=time.monotonic()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(7):
            vectors=np.clip(rng.normal(mean,sigma,(20,13)),lower,upper)
            vectors[0]=anchor if best is None else best['parameters']
            if generation==0:vectors[1]=np.r_[np.zeros(8),np.ones(4),0.]
            results=list(pool.map(trial,vectors));order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:5]]
            mean=.25*mean+.75*elite.mean(0)
            sigma=np.maximum(np.r_[np.full(8,.003),np.full(4,.004),.0002],.3*sigma+.7*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best_cost':best['cost'],'parameters':best['parameters']})
            (out/'history.json').write_text(json.dumps(history,indent=2))
            print('HARD_REFINE',generation,'cost',best['cost'],'elapsed',time.monotonic()-start,'p',best['parameters'],
                'joint_excess',[r['max_joint_increase_v59_nm'] for r in best['outcomes']],
                'means',[r['mean'] for r in best['outcomes']],flush=True)
