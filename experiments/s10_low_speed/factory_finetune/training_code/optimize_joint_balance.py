"""Small last-layer pose-weight refinement on six training conditions.

Only existing native MLP output biases change. Held-out 67001+ conditions are
never evaluated by this optimizer. Absolute physical Nm guard each motor.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from phase_onnx_bridge import PhaseOnnxBridge
from mujoco_validate import simulate
SOURCE=ROOT/'artifacts/round99_native/policy.onnx'
SCENARIOS=[None,{'seed':36062,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]},
    {'seed':36063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]}]
for i,seed in enumerate([48091,48092,48093]):
    SCENARIOS.append({'seed':seed,'payload_kg':[2.6,3.,1.5][i],'noise':True,'com_offset':[0.,[-.02,.02,-.01][i],0.],
        'pushes':[[12.,.12,30.,-30.,3.],[27.,.12,-30.,30.,-3.]]})


def bias_delta(p):
    delta=np.zeros(16,dtype=np.float32);delta[[0,3,6,9]]=p[:4]
    delta[[1,4]]=p[4];delta[[2,5]]=-2.*p[4]
    delta[[7,10]]=p[5];delta[[8,11]]=-2.*p[5]
    return delta


@lru_cache(maxsize=1)
def source_bytes():return SOURCE.read_bytes()


def modified_model(p):
    model=onnx.load_model_from_string(source_bytes())
    entry=next(v for v in model.graph.initializer if v.name=='low.mlp.6.bias')
    entry.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(entry).copy()+bias_delta(p),entry.name))
    return model


def rollout(actor,physics):
    r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
        [0.,.05,0.],duration=45.,actor=actor,physics=physics)
    t=t[t[:,0]>=10.];return r,t[:,1:4].mean(0),t[:,1:4].std(0),float((t[:,2]<0.).mean())


@lru_cache(maxsize=6)
def reference(index):
    return rollout(PhaseOnnxBridge(ROOT/'artifacts/phase_v59_full/policy.onnx'),SCENARIOS[index])


def trial(p):
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(modified_model(p).SerializeToString(),sess_options=options,providers=['CPUExecutionProvider'])
    outcomes=[]
    for i,physics in enumerate(SCENARIOS):
        actor=PhaseOnnxBridge(SOURCE);actor.session=session
        r,v,std,reverse=rollout(actor,physics);ref,rv,rs,rr=reference(i)
        rms=np.array(r['joint_torque_physics_rms_nm']);old=np.array(ref['joint_torque_physics_rms_nm'])
        excess=np.maximum(rms-old,0.)
        cost=4.*((v[1]-.05)/.025)**2+8.*(v[0]/.005)**2+2.*(v[2]/.005)**2
        cost+=3.*(std[1]/rs[1])**2+2.*reverse+30.*np.square(excess).sum()+15.*excess.max()**2
        cost+=.03*np.square(rms).sum()+300.*max(0.,np.square(rms).sum()/np.square(old).sum()-1.)**2
        cost+=10000.*r['fall_detected']+500.*(v[1]<.025)+50.*(std[1]>rs[1]*1.02)
        outcomes.append({'mean':v.tolist(),'std':std.tolist(),'reverse':reverse,'metrics':r,
            'max_joint_increase_v59_nm':float(excess.max()),'cost':float(cost)})
    costs=[r['cost'] for r in outcomes]
    return {'parameters':list(p),'cost':float(.6*np.mean(costs)+.4*max(costs)),'outcomes':outcomes}


if __name__=='__main__':
    out=ROOT/'runs/round100_joint_balance';out.mkdir(parents=True,exist_ok=True)
    mean=np.zeros(6);sigma=np.full(6,.035);rng=np.random.default_rng(20001);best=None;history=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(10):
            vectors=np.clip(rng.normal(mean,sigma,(24,6)),-.12,.12);vectors[0]=0. if best is None else best['parameters']
            results=list(pool.map(trial,vectors));order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:5]]
            mean=.3*mean+.7*elite.mean(0);sigma=np.maximum(.004,.3*sigma+.7*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best':best});(out/'history.json').write_text(json.dumps(history,indent=2))
            print('JOINT_BALANCE',generation,best['cost'],best['parameters'],'max_joint_excess',
                  [r['max_joint_increase_v59_nm'] for r in best['outcomes']],flush=True)
