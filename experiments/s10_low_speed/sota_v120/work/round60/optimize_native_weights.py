"""Small physics-based fine-tuning of native factory network weights.

Only the trained specialist's first/output layer tensors change. The untouched
factory stabilization/ordinary-speed branch remains exactly preserved.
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
SOURCE=ROOT/'artifacts/round89_400/policy.onnx'
DURATION=40.
SCENARIOS=[None,{'seed':36062,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True},
 {'seed':36063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]}]


def modify_arrays(weight,bias,output_bias,p):
    weight=weight.copy();bias=bias.copy();output_bias=output_bias.copy()
    common,gxy,gz,phase,heading=p
    # Compensate the Fourier change at phase=0 so inactive X is not shifted.
    bias+=(1.-phase)*weight[:,[58,60,62,64]].sum(-1)
    weight[:,:2]*=gxy;weight[:,2]*=gz
    weight[:,57:65]*=phase;weight[:,65]*=heading
    output_bias[12:]+=common
    return weight,bias,output_bias


@lru_cache(maxsize=1)
def source_bytes():return SOURCE.read_bytes()


def modified_model(p,source_path=None):
    model=onnx.load(str(source_path)) if source_path else onnx.load_model_from_string(source_bytes())
    entries={v.name:v for v in model.graph.initializer}
    names=['low.mlp.0.weight','low.mlp.0.bias','low.mlp.6.bias']
    arrays=[numpy_helper.to_array(entries[k]) for k in names]
    for name,array in zip(names,modify_arrays(*arrays,p)):
        entries[name].CopyFrom(numpy_helper.from_array(array.astype(np.float32),name))
    return model


class AdjustedBridge(PhaseOnnxBridge):
    def __init__(self,p):
        super().__init__(SOURCE)
        options=ort.SessionOptions();options.intra_op_num_threads=1
        self.session=ort.InferenceSession(modified_model(p).SerializeToString(),sess_options=options,providers=['CPUExecutionProvider'])


@lru_cache(maxsize=1)
def references():
    data=json.loads((ROOT/'results/round60_100_cpu/metrics.json').read_text())
    return {r['scenario']:r for r in data if r['tag']=='v59'}


def trial(p):
    outcomes=[]
    for i,physics in enumerate(SCENARIOS):
        actor=AdjustedBridge(tuple(p))
        r,t=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=DURATION,actor=actor,physics=physics)
        t=t[t[:,0]>=10.];v=t[:,1:4].mean(0);std=t[:,1:4].std(0)
        old=references()[['nominal','load3kg','push3kg'][i]]
        rms=np.array(r['joint_torque_physics_rms_nm']);oldrms=np.array(old['metrics']['joint_torque_physics_rms_nm'])
        ratio=np.square(rms).sum()/np.square(oldrms).sum()
        reverse=float((t[:,2]<0.).mean())
        cost=4.*((v[1]-.05)/.025)**2+2.*(v[0]/.007)**2+2.*(v[2]/.008)**2
        cost+=2.*(std[1]/.06)**2+.4*(std[0]/.04)**2+.4*(std[2]/.09)**2+4.*reverse
        cost+=5.*np.square(np.maximum(rms-oldrms,0.)).sum()+100.*max(0.,ratio-1.02)**2
        cost+=2000.*r['fall_detected']+100.*(v[1]<.025)
        outcomes.append({'metrics':r,'mean':v.tolist(),'std':std.tolist(),'reverse':reverse,
            'torque2_ratio_v59':float(ratio),'max_joint_increase_v59_nm':float((rms-oldrms).max()),'cost':float(cost)})
    values=[r['cost'] for r in outcomes]
    return {'parameters':list(p),'cost':float(.5*np.mean(values)+.5*max(values)),'outcomes':outcomes}


if __name__=='__main__':
    out=ROOT/'runs/round91_native_weight_cem';out.mkdir(parents=True,exist_ok=True)
    lower=np.array([-.02,.65,.7,.88,.8]);upper=np.array([.02,1.5,1.5,1.08,1.4])
    initial=np.array([0.,1.,1.,1.,1.]);mean=(initial-lower)/(upper-lower)
    sigma=np.full(5,.15);rng=np.random.default_rng(19101);best=None;history=[]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(12):
            vectors=np.clip(rng.normal(mean,sigma,(24,5)),0.,1.);vectors[0]=mean
            if best:vectors[1]=(np.array(best['parameters'])-lower)/(upper-lower)
            results=list(pool.map(trial,[lower+v*(upper-lower) for v in vectors]))
            order=np.argsort([r['cost'] for r in results]);elite=vectors[order[:5]]
            mean=.3*mean+.7*elite.mean(0);sigma=np.maximum(.015,.3*sigma+.7*elite.std(0))
            if best is None or results[order[0]]['cost']<best['cost']:best=results[order[0]]
            (out/'best.json').write_text(json.dumps(best,indent=2));(out/f'generation_{generation:02d}.json').write_text(json.dumps(results,indent=2))
            history.append({'generation':generation,'best':best});(out/'history.json').write_text(json.dumps(history,indent=2))
            print('NATIVE_CEM',generation,best['cost'],'p',best['parameters'],'means',[r['mean'] for r in best['outcomes']],
                'stds',[r['std'] for r in best['outcomes']],'heat',[r['torque2_ratio_v59'] for r in best['outcomes']],flush=True)
