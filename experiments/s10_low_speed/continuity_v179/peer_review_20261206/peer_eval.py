"""Offline, matched-condition checks of two public task1 submissions.

Factory/assist/coordination/v120 share the same simulation and actuator limits.
The coordination adapter retains the author's privileged MuJoCo-state inputs.
This does not modify or publish any submitted candidate.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort
import scipy

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(ROOT/'round112'), str(ROOT), str(HERE/'coordination/s10_lateral_sim_trial')]
from recovery_bridge import RecoveryBridge
from coordinator import ForwardCoordinator, LateralCoordinator, YawCoordinator

FACTORY = ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'
XML = ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'
SDK_XML = ROOT/'sdk_deploy/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10_track.xml'
POLICY_ORDER = np.array([0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15])
ROBOT_ORDER = np.argsort(POLICY_ORDER)


def assist(v, target, plateau, band, proportional):
    # Exact branches and float32 arithmetic of solution_low_speed_assist_v2.diff.
    v, target, plateau, band = map(np.float32, (v, target, plateau, band))
    if v <= np.float32(1e-6) or v >= band:
        return v
    if not proportional:
        if v <= np.float32(.02):
            return target*(v/np.float32(.02))
        if v <= plateau:
            return target
        return target+(v-plateau)*((band-target)/(band-plateau))
    return target*(v/np.float32(.05)) if v <= np.float32(.05) else target


def mapped(command):
    scales = np.asarray(command, dtype=np.float32)/np.array([1.5,.5,.6], dtype=np.float32)
    values = [assist(scales[0],.07,.05,.07,True), assist(scales[1],.56,.12,.20,False), assist(scales[2],.60,.12,.20,False)]
    return np.array(values, dtype=np.float32)*np.array([1.5,.5,.6], dtype=np.float32)


class Factory:
    def __init__(self, mode):
        opts = ort.SessionOptions(); opts.intra_op_num_threads=1; opts.inter_op_num_threads=1
        self.session = ort.InferenceSession(str(FACTORY), opts, providers=['CPUExecutionProvider'])
        self.mode = mode
        self.coordinator = None

    def __call__(self, obs, t):
        if self.mode == 'assist':
            obs=obs.copy(); obs[6:9]=mapped(obs[6:9])
        return self.session.run(['actions'], {'obs':obs[None]})[0][0]

    def apply_targets(self, model, data, t, command, position, velocity, kp, kd):
        if self.mode != 'coordination' or t < 4.:
            return position, velocity, kp, kd
        if self.coordinator is None:
            kind = YawCoordinator if YawCoordinator.motion_command(command) else LateralCoordinator
            if kind is LateralCoordinator and command[0] != 0. and ForwardCoordinator.motion_command(command):
                kind=ForwardCoordinator
            self.coordinator=kind(model, data)
        targets=self.coordinator.apply(data,t-4.,command,*[a[ROBOT_ORDER].copy() for a in [position,velocity,kp,kd]])
        return tuple(a[POLICY_ORDER] for a in targets)


def make_harness():
    # Preserve the established validator and add a target hook at the PD boundary.
    source=(ROOT/'mujoco_validate.py').read_text()
    old="            target_vel[12:]=action[12:]*5.\n"
    assert source.count(old)==1
    source=source.replace(old,old+"            if actor is not None and hasattr(actor,'apply_targets'):\n                target_pos,target_vel,kp,kd=actor.apply_targets(model,data,t,cmd,target_pos,target_vel,kp,kd)\n")
    old2="    for step in range(round(duration/model.opt.timestep)):\n"
    assert source.count(old2)==1
    source=source.replace(old2,"    physical_hash=__import__('hashlib').sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in [model.body_mass,model.body_inertia,model.body_ipos,model.geom_friction,data.qpos,data.qvel,kp,kd,strength,position_bias])).hexdigest()\n"+old2)
    old3="return {'command':list(command),'velocity_mean'"
    assert source.count(old3)==1
    source=source.replace(old3,"return {'initial_physical_sha256':physical_hash,'command':list(command),'velocity_mean'")
    path=HERE/'matched_mujoco_validate.py';path.write_text(source)
    return hashlib.sha256(source.encode()).hexdigest()


def evaluate(task):
    from matched_mujoco_validate import simulate
    name,mode,command,physics,duration,timestep,xml,schedule,out=task
    actor=RecoveryBridge(ROOT/'artifacts/round120_selected/policy.onnx') if mode=='v120' else Factory(mode)
    started=time.monotonic()
    metrics,trace=simulate(xml,'',command,duration=duration,actor=actor,physics=physics,timestep=timestep,command_schedule=schedule)
    np.save(Path(out)/(mode+'_'+name+'.npy'),trace)
    steady=trace[trace[:,0]>=10.]
    if schedule is None: intervals={'steady':steady}
    else:intervals={'before_threshold':trace[(trace[:,0]>=10.)&(trace[:,0]<24.)], 'after_threshold':trace[trace[:,0]>=30.]}
    windows={k:{'mean_velocity':v[:,1:4].mean(0).tolist(),'std_velocity':v[:,1:4].std(0).tolist()} for k,v in intervals.items()}
    return {'case':name,'controller':mode,'command_SI':command,'physics':physics,'duration_s':duration,
        'timestep_s':timestep,'xml':xml,'command_schedule':schedule,'metrics':metrics,'windows':windows,
        'wall_seconds':round(time.monotonic()-started,3)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=4);p.add_argument('--suite',choices=['standard','extended'],default='standard');a=p.parse_args()
    out=HERE/('matched_'+a.suite);out.mkdir(exist_ok=True)
    harness_sha=make_harness()
    assert hashlib.sha256(FACTORY.read_bytes()).hexdigest()=='92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d'
    modes=['factory','assist','coordination','v120']
    commands=[('x',[.05,0.,0.]),('y',[0.,.05,0.]),('yaw',[0.,0.,.05])]
    scenarios=[('nominal',None),('load3kg',{'seed':86062,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]}),
        ('push3kg',{'seed':86063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]})]
    cases=[]
    if a.suite=='standard':
        for axis,command in commands:
            for name,physics in scenarios:cases.append((axis+'_'+name,command,physics,60.,.002,str(XML),None))
    else:
        pushes=[[float(t),.12,0.,30.,0.] for t in range(12,590,20)]+[[float(t),.12,0.,0.,3.] for t in range(22,590,20)]
        cases.append(('y_long600',[0.,.05,0.],{'seed':86123,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.],'pushes':pushes},600.,.002,str(XML),None))
        for axis,command in commands:
            cases.append((axis+'_1ms',command,None,60.,.001,str(XML),None))
            high=np.array(command)*(.074/.05); upper=np.array(command)*(.076/.05)
            cases.append((axis+'_threshold_switch',high.tolist(),None,44.,.002,str(XML),[[0.,[0.,0.,0.]],[4.,high.tolist()],[24.,upper.tolist()]]))
        for axis,command in [('x',[.5,0.,0.]),('y',[0.,.3,0.]),('yaw',[0.,0.,.4])]:
            cases.append((axis+'_common',command,None,30.,.002,str(XML),None))
        # Actual SDK track asset, from its default spawn. This is not a complete obstacle acceptance matrix.
        for axis,command in [('x',[.5,0.,0.]),('y',[0.,.05,0.])]:
            cases.append((axis+'_sdk_track',command,None,60.,.002,str(SDK_XML),None))
    tasks=[(name,mode,command,physics,duration,dt,xml,schedule,str(out)) for name,command,physics,duration,dt,xml,schedule in cases for mode in modes]
    stamp={'python':platform.python_version(),'platform':platform.platform(),'mujoco':mujoco.__version__,'onnxruntime':ort.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'harness_sha256':harness_sha,'command_units':'SI; assist converts through SDK scales then applies original patch','coordination_privileged_inputs':True,'official_acceptance':False}
    (out/'environment.json').write_text(json.dumps(stamp,indent=2))
    rows=[];errors=[]
    with ProcessPoolExecutor(a.jobs,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(evaluate,t):t for t in tasks}
        for f in as_completed(futures):
            task=futures[f]
            try:
                row=f.result();rows.append(row)
                print('PEER_TEST',len(rows)+len(errors),'/',len(tasks),row['case'],row['controller'],row['windows'], 'fall',row['metrics']['fall_detected'],flush=True)
            except Exception as e:
                errors.append({'case':task[0],'controller':task[1],'error':repr(e)})
                print('PEER_TEST_ERROR',errors[-1],flush=True)
            (out/'metrics.json').write_text(json.dumps({'environment':stamp,'rows':rows,'errors':errors},indent=2))
    assert not errors,errors
    for name,*_ in cases:
        hashes={r['metrics']['initial_physical_sha256'] for r in rows if r['case']==name}
        assert len(hashes)==1,(name,hashes)
    print('PEER_SUITE_COMPLETE',a.suite,len(rows),'same physical hashes',flush=True)


if __name__=='__main__':main()
