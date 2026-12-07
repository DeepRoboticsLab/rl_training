"""Unpublished native-weight continuation with physical per-motor objectives.

Optimizes eight output-bias coordinates and four existing phase weight gains.
All hidden feedback weights and the original safety branch are preserved.
Validation seeds are separate and are never used by this search.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'round112')]
from phase_onnx_bridge import PhaseOnnxBridge
from mujoco_validate import simulate
SOURCE=ROOT/'artifacts/round109_eligible/policy.onnx'
REFERENCE_SOURCE=SOURCE
DURATION=40.
SCENARIOS=[None,
    {'seed':261201,'payload_kg':3.,'noise':True,'com_offset':[.01,.02,0.]},
    {'seed':261202,'payload_kg':3.,'noise':True,'com_offset':[-.01,-.02,0.]},
    {'seed':261203,'payload_kg':3.,'noise':True,'pushes':[[12.,.12,0.,30.,0.],[27.,.12,30.,0.,0.],[34.,.12,0.,0.,3.]]},
    {'seed':261204,'payload_kg':1.5,'noise':True,'com_offset':[.005,.012,0.],
     'pushes':[[12.,.12,30.,-30.,3.],[27.,.12,-30.,30.,-3.]]},
    {'seed':261205,'payload_kg':2.5,'noise':True,'com_offset':[-.005,-.012,0.],
     'pushes':[[12.,.12,-30.,-30.,3.],[27.,.12,30.,30.,-3.]]}]


def bias_delta(p):
    d=np.zeros(16,dtype=np.float32)
    d[[0,3,6,9]]=p[:4]
    d[[1,4,7,10]]=p[4:8]
    d[[2,5,8,11]]=-2.*np.asarray(p[4:8])
    if len(p)>12:d[12:]+=p[12]
    return d


@lru_cache(maxsize=1)
def source_bytes():return SOURCE.read_bytes()


def modified_model(p):
    model=onnx.load_model_from_string(source_bytes())
    for entry in model.graph.initializer:
        if entry.name=='low.mlp.6.bias':
            entry.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(entry).copy()+bias_delta(p),entry.name))
        if entry.name=='low.mlp.0.weight':
            w=numpy_helper.to_array(entry).copy()
            for k,g in enumerate(p[8:12]):w[:,57+2*k:59+2*k]*=g
            entry.CopyFrom(numpy_helper.from_array(w,entry.name))
    return model


def rollout(actor,physics):
    actions=[]
    original=actor.__class__.__call__
    class Record:
        def set_orientation(self,x):actor.set_orientation(x)
        def set_torques(self,x):actor.set_torques(x)
        def __call__(self,obs,t):
            a=original(actor,obs,t)
            if t>=6.:actions.append(a.copy())
            return a
    r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
        [0.,.05,0.],duration=DURATION,actor=Record(),physics=physics)
    t=t[t[:,0]>=10.]
    delta=np.abs(np.diff(np.array(actions),axis=0))
    return {'metrics':r,'mean':t[:,1:4].mean(0).tolist(),'std':t[:,1:4].std(0).tolist(),
        'reverse':float((t[:,2]<0).mean()),
        'leg99':float(np.quantile(delta[:,:12]*np.array([.125,.25,.25]*4),.99)),
        'wheel99':float(np.quantile(delta[:,12:]*5.,.99))}


@lru_cache(maxsize=64)
def reference(tag,index):
    path=REFERENCE_SOURCE if tag=='v110' else ROOT/'artifacts/phase_v59_full/policy.onnx'
    return rollout(PhaseOnnxBridge(path),SCENARIOS[index])


def trial(p):
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(modified_model(p).SerializeToString(),sess_options=options,providers=['CPUExecutionProvider'])
    outcomes=[]
    for i,physics in enumerate(SCENARIOS):
        actor=PhaseOnnxBridge(SOURCE);actor.session=session
        r=rollout(actor,physics);ref=reference('v110',i);v59=reference('v59',i)
        rms=np.array(r['metrics']['joint_torque_physics_rms_nm'])
        old=np.array(v59['metrics']['joint_torque_physics_rms_nm'])
        current=np.array(ref['metrics']['joint_torque_physics_rms_nm'])
        excess=np.maximum(rms-old,0.);v=np.array(r['mean']);std=np.array(r['std'])
        load_ratio=float(np.square(rms).sum()/np.square(current).sum())
        cost=3.*((v[1]-.05)/.015)**2+4.*(v[0]/.003)**2+1.*(v[2]/.004)**2
        cost+=5.*(std[1]/ref['std'][1])**2+2.*r['reverse']
        cost+=15.*np.square(excess).sum()+20.*excess.max()**2
        cost+=3.*load_ratio+40.*max(0.,load_ratio-1.02)**2
        cost+=2.*(r['leg99']/ref['leg99'])**2+(r['wheel99']/ref['wheel99'])**2
        cost+=10000.*r['metrics']['fall_detected']+500.*(v[1]<.025)
        cost+=100.*max(0.,std[1]/ref['std'][1]-1.03)**2
        r.update(cost=float(cost),max_joint_increase_v59_nm=float(excess.max()),
            max_joint_increase_v110_nm=float((rms-current).max()),load_ratio_v110=load_ratio)
        outcomes.append(r)
    costs=[r['cost'] for r in outcomes]
    return {'parameters':list(p),'cost':float(.65*np.mean(costs)+.35*max(costs)),'outcomes':outcomes}


if __name__=='__main__':
    out=ROOT/'runs/round112_weight_refinement';out.mkdir(parents=True,exist_ok=True)
    mean=np.r_[np.zeros(8),np.ones(4)];sigma=np.r_[np.full(4,.045),np.full(4,.025),np.full(4,.035)]
    lower=np.r_[np.full(4,-.16),np.full(4,-.08),np.full(4,.82)]
    upper=np.r_[np.full(4,.16),np.full(4,.08),np.full(4,1.08)]
    rng=np.random.default_rng(261212);best=None;history=[];start=time.monotonic()
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(9):
            vectors=np.clip(rng.normal(mean,sigma,(20,12)),lower,upper)
            vectors[0]=np.r_[np.zeros(8),np.ones(4)] if best is None else best['parameters']
            if generation==0:vectors[1]=np.r_[np.zeros(8),np.full(4,.95)]
            results=list(pool.map(trial,vectors));order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:5]]
            mean=.25*mean+.75*elite.mean(0)
            sigma=np.maximum(np.r_[np.full(8,.004),np.full(4,.005)],.3*sigma+.7*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best_cost':best['cost'],'parameters':best['parameters']})
            (out/'history.json').write_text(json.dumps(history,indent=2))
            print('WEIGHT_REFINE',generation,'cost',best['cost'],'elapsed',time.monotonic()-start,'p',best['parameters'],
                'joint_excess',[r['max_joint_increase_v59_nm'] for r in best['outcomes']],flush=True)
