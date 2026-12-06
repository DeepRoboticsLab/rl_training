"""Portable exact-ONNX paired comparison; requires no Isaac, ROS or robot."""
import argparse,json
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge
p=argparse.ArgumentParser();p.add_argument('--axis',choices=['x','y','yaw','all'],default='all')
p.add_argument('--xml',required=True);p.add_argument('--duration',type=float,default=60.);p.add_argument('--seed',type=int)
p.add_argument('--payload_kg',type=float,default=0.);p.add_argument('--com_y',type=float,default=0.);p.add_argument('--com_x',type=float,default=0.)
p.add_argument('--noise',action='store_true');p.add_argument('--push',action='store_true');p.add_argument('--output',default='reproduction')
p.add_argument('--conditions_path');p.add_argument('--scenario')
p.add_argument('--timestep',type=float,default=.002);p.add_argument('--record',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parent.parent;out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
physics=None
if a.seed is not None or a.payload_kg or a.com_x or a.com_y or a.noise:
 physics={'seed':a.seed if a.seed is not None else 2026,'payload_kg':a.payload_kg,'noise':a.noise,'com_offset':[a.com_x,a.com_y,0.]}
if a.push:
 if physics is None:physics={'seed':2026,'payload_kg':a.payload_kg,'noise':a.noise,'com_offset':[0.,a.com_y,0.]}
 physics['pushes']=[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]
if a.conditions_path:
 physics=next(row['physics'] for row in json.loads(Path(a.conditions_path).read_text())['scenarios'] if row['name']==a.scenario)
rows=[]
for axis in ['x','y','yaw'] if a.axis=='all' else [a.axis]:
 command=np.eye(3)[['x','y','yaw'].index(axis)]*.05
 for tag,path in [('original',root/'model/original_policy.onnx'),('factory_finetune',root/'model/policy.onnx')]:
  r,t=simulate(a.xml,'',command,duration=a.duration,physics=physics,timestep=a.timestep,actor=PhaseOnnxBridge(path),video_path=out/(tag+'_'+axis+'.mp4') if a.record else None)
  steady=t[t[:,0]>=10.];row={'tag':tag,'axis':axis,'physics':physics,'metrics':r,'steady_mean':steady[:,1:4].mean(0).tolist(),'steady_std':steady[:,1:4].std(0).tolist()}
  rows.append(row);np.save(out/(tag+'_'+axis+'.npy'),t);print(json.dumps(row),flush=True)
(out/'metrics.json').write_text(json.dumps(rows,indent=2))
