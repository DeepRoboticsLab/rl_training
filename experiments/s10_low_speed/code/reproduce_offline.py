"""Standalone package reproduction; no ROS/DDS or robot connection."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--axis',choices=['all','x','y','yaw'],default='all')
    p.add_argument('--duration',type=float,default=60.);p.add_argument('--timestep',type=float,default=.002)
    p.add_argument('--seed',type=int);p.add_argument('--payload_kg',type=float,default=0.)
    p.add_argument('--com_y',type=float,default=0.);p.add_argument('--noise',action='store_true')
    p.add_argument('--push',action='store_true');p.add_argument('--record',action='store_true')
    p.add_argument('--output',type=Path);args=p.parse_args()
    output=args.output or args.root/'reproduction_result';output.mkdir(parents=True,exist_ok=True)
    physics=None
    if args.seed is not None or args.payload_kg or args.com_y or args.noise or args.push:
        physics={'seed':args.seed if args.seed is not None else 2026,'payload_kg':args.payload_kg,
                 'com_offset':[0.,args.com_y,0.],'noise':args.noise}
        if args.push:physics['pushes']=[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]
    results={}
    for axis in ['x','y','yaw'] if args.axis=='all' else [args.axis]:
        command=np.eye(3)[['x','y','yaw'].index(axis)]*.05
        xml=str(args.root/'assets/mjcf/S10.xml')
        baseline,_=simulate(xml,str(args.root/'model/original_policy.onnx'),command,
            duration=args.duration,physics=physics,timestep=args.timestep)
        actor=PhaseOnnxBridge(args.root/'model/policy.onnx')
        candidate,trace=simulate(xml,'',command,duration=args.duration,physics=physics,timestep=args.timestep,
            actor=actor,video_path=output/(axis+'.mp4') if args.record else None)
        result={'command':command.tolist(),'baseline':baseline,'candidate':candidate,
                'integrated_torque_ratio':candidate['torque_squared_sum_physics_mean']/baseline['torque_squared_sum_physics_mean'],
                'recovery_events':actor.recovery_count}
        results[axis]=result;np.save(output/(axis+'.npy'),trace)
        print(axis,json.dumps(result),flush=True)
    (output/'metrics.json').write_text(json.dumps({'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'mujoco':mujoco.__version__,'onnxruntime':onnxruntime.__version__,'physics':physics,'cases':results},indent=2))
