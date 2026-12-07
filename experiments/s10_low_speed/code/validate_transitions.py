from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge

ROOT=Path(__file__).resolve().parent
SCHEDULE=[(0.,[0.,0.,0.]),(4.,[0.,.05,0.]),(20.,[0.,0.,0.]),(25.,[0.,0.,.05]),
          (45.,[0.,0.,0.]),(50.,[.05,0.,0.]),(70.,[0.,0.,0.]),(75.,[0.,.05,0.]),
          (95.,[0.,0.,0.]),(100.,[0.,0.,.05]),(120.,[0.,0.,0.])]


def trial(task):
    policy,seed,output,schedule=task
    physics=None if seed<0 else {'seed':seed,'payload_kg':3.,'noise':True}
    xml=str(ROOT.parent/'assets/mjcf/S10.xml')
    base=str(ROOT.parent/'model/original_policy.onnx')
    baseline,_=simulate(xml,base,[0.,0.,0.],duration=125.,physics=physics,command_schedule=schedule)
    actor=PhaseOnnxBridge(policy)
    candidate,trace=simulate(xml,'',[0.,0.,0.],duration=125.,physics=physics,actor=actor,command_schedule=schedule)
    windows=[]
    for (start,command),(end,_) in zip(schedule,schedule[1:]):
        if start<4.:continue
        mask=(trace[:,0]>=start+2.)&(trace[:,0]<end)
        v=trace[mask,1:4].mean(0)
        axis=int(np.argmax(np.abs(command)))
        windows.append({'start':start,'end':end,'command':command,'velocity_mean':v.tolist(),
                        'direction_pass':bool(v[axis]>.01) if max(command)>0. else None})
    np.save(Path(output)/f'seed_{seed}.npy',trace)
    return {'seed':seed,'baseline':baseline,'candidate':candidate,'windows':windows,
            'recovery_events':actor.recovery_count,'torque2_ratio':candidate['torque_squared_sum_mean']/baseline['torque_squared_sum_mean']}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--output',required=True)
    p.add_argument('--direct_switch',action='store_true');p.add_argument('--seed_start',type=int,default=8701)
    args=p.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    schedule=SCHEDULE if not args.direct_switch else [(0.,[0.,0.,0.]),(4.,[0.,.05,0.]),(20.,[0.,0.,.05]),
        (40.,[0.,.05,0.]),(60.,[.05,0.,0.]),(80.,[0.,0.,0.]),(85.,[0.,0.,.05]),(105.,[0.,.05,0.]),(120.,[0.,0.,0.])]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(trial,[(args.policy,seed,args.output,schedule) for seed in [-1]+list(range(args.seed_start,args.seed_start+4))]))
    report={'args':vars(args),'schedule':schedule,'cases':results,'summary':{
        'fall_count':sum(r['candidate']['fall_detected'] for r in results),
        'direction_pass':all(all(w['direction_pass'] is not False for w in r['windows']) for r in results),
        'torque_ratio_max':max(r['torque2_ratio'] for r in results)}}
    (output/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['summary']))
    for r in results:print(r['seed'],r['windows'],flush=True)
