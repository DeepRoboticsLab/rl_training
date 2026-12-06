"""Paired native MuJoCo checks of the exact deployable ONNX and SDK states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge

ROOT=Path(__file__).resolve().parent


def trial(task):
    policy,name,command,physics,duration,timestep,record,output=task
    baseline=str(ROOT.parent/'model/original_policy.onnx')
    xml=str(ROOT.parent/'assets/mjcf/S10.xml')
    original,_=simulate(xml,baseline,command,duration=duration,physics=physics,timestep=timestep)
    video=Path(output)/(name+'.mp4') if record else None
    candidate,trace=simulate(xml,'',command,duration=duration,physics=physics,timestep=timestep,
                             actor=PhaseOnnxBridge(policy),video_path=video)
    rms=np.array(candidate['joint_torque_rms_nm'])/np.maximum(.05,original['joint_torque_rms_nm'])
    axis=int(np.argmax(np.abs(command)))
    result={'name':name,'command':command,'physics':physics,'original':original,'candidate':candidate,
            'direction_pass':bool(candidate['velocity_mean'][axis]>.01 and not candidate['fall_detected']),
            'torque2_ratio':candidate['torque_squared_sum_mean']/original['torque_squared_sum_mean'],
            'joint_rms_ratios':rms.tolist(),
            'maximum_joint_rms_ratio':max(candidate['joint_torque_rms_nm'])/max(original['joint_torque_rms_nm']),
            'velocity_std':trace[:,1:4].std(0).tolist()}
    if 'torque_squared_sum_physics_mean' in candidate:
        result['physics_torque2_ratio']=candidate['torque_squared_sum_physics_mean']/original['torque_squared_sum_physics_mean']
        result['physics_max_joint_rms_ratio']=max(candidate['joint_torque_physics_rms_nm'])/max(original['joint_torque_physics_rms_nm'])
    np.save(Path(output)/(name+'.npy'),trace)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--policy',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seeds',type=int,default=20)
    p.add_argument('--seed_start',type=int,default=6000)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--duration',type=float,default=40.)
    p.add_argument('--timestep',type=float,default=.002)
    p.add_argument('--matrix',action='store_true')
    p.add_argument('--record',action='store_true')
    p.add_argument('--lateral_only','--single_axis',dest='lateral_only',action='store_true')
    p.add_argument('--test_axis',choices=['x','y','yaw'],default='y')
    args=p.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    command=[0.,0.,0.];command[['x','y','yaw'].index(args.test_axis)]=.05
    cases=[('nominal_'+args.test_axis,command,None)]
    if args.matrix:
        if not args.lateral_only:
            cases += [('nominal_x',[.05,0.,0.],None),('nominal_yaw',[0.,0.,.05],None)]
        for load in [0.,1.,2.,3.]:
            for offset in [-.02,.02]:
                cases.append((f'load_{load}_com_{offset}',command,
                    {'seed':901,'payload_kg':load,'com_offset':[0.,offset,0.],'noise':True}))
        for sign in [-1,1]:
            cases.append((f'push_{sign}',command,{'seed':902,'noise':True,
                'pushes':[[10.,.12,0.,sign*30.,0.],[20.,.12,sign*30.,0.,0.],[30.,.12,0.,0.,sign*3.]]}))
    cases += [(f'seed_{args.seed_start+i}',command,{'seed':args.seed_start+i}) for i in range(args.seeds)]
    tasks=[(args.policy,name,command,physics,args.duration,args.timestep,args.record and physics is None,args.output)
           for name,command,physics in cases]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(trial,tasks))
    summary={'cases':len(results),'direction_success':float(np.mean([r['direction_pass'] for r in results])),
             'fall_count':sum(r['candidate']['fall_detected'] for r in results),
             'torque_ratio_max':max(r['torque2_ratio'] for r in results),
             'max_joint_rms_ratio_max':max(r['maximum_joint_rms_ratio'] for r in results),
             'individual_joint_rms_ratio_max':max(max(r['joint_rms_ratios']) for r in results),
             'heading_rms_max':max(r['candidate']['heading_error_rms_rad'] for r in results)}
    report={'args':vars(args),'summary':summary,'cases':results}
    (output/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(summary,indent=2))
    for r in results:
        print(r['name'],'v',r['candidate']['velocity_mean'],'fall',r['candidate']['fall_detected'],
              'heat_ratio',round(r['torque2_ratio'],3),'max_joint_ratio',round(r['maximum_joint_rms_ratio'],3))


if __name__=='__main__':main()
