"""Physics search of a phase-conditioned lateral policy, with saved raw outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from s10_phase_gait import PhaseGaitNumpy,DEFAULT_PARAMETERS,PARAMETER_NAMES

ROOT=Path(__file__).resolve().parent
BOUNDS=np.array([[.435,.46],[.065,.15],[-.04,.06],[.7,2.],[.60,.87],[.006,.04],
                 [0.,.3],[0.,.2],[0.,.04],[.2,2.],[0.,8.],[-1e-6,1e-6],
                 [0.,.6],[0.,1.],[.6,1.8],[.75,1.],[0.,.025]])

def trial(task):
    parameters,seeds,duration=task
    measurements=[]
    for seed in seeds:
        actor=PhaseGaitNumpy(ROOT.parent/'model/original_policy.onnx',parameters)
        physics=seed if isinstance(seed,dict) else (None if seed<0 else {'seed':seed})
        metrics,trace=simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=duration,actor=actor,physics=physics)
        v=np.array(metrics['velocity_mean'])
        error=np.sum(((v-[0.,.05,0.])/[.05,.05,.03])**2)
        jitter=np.std(trace[:,1:4],axis=0)
        cost=error+.2*np.sum((jitter[:2]/[.05,.10])**2)+.5*(jitter[2]/.05)**2
        cost+=10.*max(0.,metrics['torque_squared_sum_mean']/160.-1.)**2
        cost+=2.*max(0.,max(metrics['joint_torque_rms_nm'])/5.77-1.)**2
        cost+=.5*max(0.,metrics['mechanical_power_abs_mean_w']/13.22-1.)**2
        cost+=(metrics['heading_error_rms_rad']/.1)**2
        cost+=25.*(v[1]<.012)+1000.*metrics['fall_detected']
        cost+=100.*max(0.,.38-metrics['base_height_mean_m'])**2/.1**2
        measurements.append({'seed':seed,'cost':float(cost),'metrics':metrics,'velocity_std':jitter.tolist()})
    costs=[m['cost'] for m in measurements]
    return {'parameters':list(parameters),'cost':float(.5*np.mean(costs)+.5*np.max(costs)),
            'outcomes':measurements}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--population',type=int,default=48)
    p.add_argument('--generations',type=int,default=12)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--stress',action='store_true')
    p.add_argument('--physics_seeds',type=int,nargs='+')
    p.add_argument('--initial')
    p.add_argument('--duration',type=float,default=20.)
    args=p.parse_args()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    mean=np.array(DEFAULT_PARAMETERS)
    if args.initial:
        mean=np.array(json.loads(Path(args.initial).read_text())['parameters'])
        if len(mean)==12:
            mean=np.r_[mean,[.1,.1,1.,1.,.01]]
    bounds=BOUNDS.copy()
    if len(mean)>17:
        bounds=np.r_[bounds,np.array([[.05,.5],[.3,.7],[.5,1.],[.0,.10],[.015,.07],[0.,1.],[-.15,.15]])[:len(mean)-17]]
    sigma=(bounds[:,1]-bounds[:,0])*.22
    minimum=(bounds[:,1]-bounds[:,0])*.025
    covariance=np.diag(sigma**2)
    best=None
    history=[]
    seeds=args.physics_seeds or ([-1,2026,2027] if args.stress else [-1])
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        for generation in range(args.generations):
            candidates=np.clip(mean+rng.multivariate_normal(np.zeros(len(mean)),covariance,size=args.population),bounds[:,0],bounds[:,1])
            candidates[0]=mean
            if best:candidates[1]=best['parameters']
            results=list(pool.map(trial,[(c,seeds,args.duration) for c in candidates]))
            results.sort(key=lambda item:item['cost'])
            if best is None or results[0]['cost']<best['cost']:
                best=results[0]
            history.append({'generation':generation,'trials':results})
            elite=np.array([r['parameters'] for r in results[:max(6,args.population//6)]])
            new_mean=elite.mean(0)
            covariance=.7*covariance+.3*np.cov(elite,rowvar=False)+np.diag(minimum**2)
            mean=.3*mean+.7*new_mean
            names=PARAMETER_NAMES+['target_smoothing','minimum_knee_flexion','wheel_smoothing'][:max(0,len(mean)-17)]
            report={'generation':generation,**best,'parameter_names':names,'args':vars(args)}
            (out/'best.json').write_text(json.dumps(report,indent=2))
            (out/'history.json').write_text(json.dumps(history))
            print('PHASE_SEARCH',json.dumps(report),flush=True)

if __name__=='__main__':
    main()
