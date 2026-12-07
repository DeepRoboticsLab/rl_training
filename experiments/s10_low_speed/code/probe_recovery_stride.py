from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge
from s10_phase_gait import PhaseGaitNumpy,reference_numpy

ROOT=Path(__file__).resolve().parent


class ClockGaitNumpy(PhaseGaitNumpy):
    def __init__(self,parameters,settings,**trajectory):
        super().__init__(ROOT.parent/'model/original_policy.onnx',parameters)
        self.clock=PhaseOnnxBridge(ROOT/'artifacts/phase_v20_0/policy.onnx',recovery=settings)
        self.clock.period=parameters[3]
        self.trajectory=trajectory
    def set_orientation(self,rotation):self.clock.set_orientation(rotation)
    def set_torques(self,torques):self.clock.set_torques(torques)
    def __call__(self,obs,t):
        self.clock(obs,t)
        original=self.session.run(['actions'],{'obs':obs[None]})[0][0]
        if not self.clock.active:return original
        phase,blend,heading=self.clock.last_input[57:60]
        reference=reference_numpy(obs,phase,self.parameters,heading,**self.trajectory)
        reference[12:]+=self.parameters[11]*original[12:]
        smoothing=np.array([self.parameters[17]]*12+[self.parameters[19]]*4)
        reference=obs[41:57]+smoothing*(reference-obs[41:57])
        return (original+blend*(reference-original)).astype(np.float32)


def trial(parameters):
    settings={'trigger_tilt':.18,'settle_tilt':.06,'settle_gyro':.4,'settle_s':.3}
    pushes=[]
    for i,t in enumerate(range(10,396,20)):
        sign=1 if i%2==0 else -1
        pushes.append([float(t),.12,30.*sign if i%3==0 else 0.,30.*sign if i%3==1 else 0.,3.*sign if i%3==2 else 0.])
    scenarios=[{'seed':9098,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True},
               {'seed':9097,'payload_kg':3.,'noise':True,'pushes':pushes}]
    outcomes=[]
    for physics in scenarios:
        actor=ClockGaitNumpy(parameters,settings)
        result,_=simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=400.,actor=actor,physics=physics)
        cost=1000.*result['fall_detected']+25.*(result['velocity_mean'][1]<.012)
        cost+=((result['velocity_mean'][1]-.05)/.05)**2+max(0.,result['torque_squared_sum_mean']/180.-1.)**2*20.
        outcomes.append({'physics':physics,'metrics':result,'recovery_count':actor.clock.recovery_count,'cost':cost})
    cost=.5*np.mean([r['cost'] for r in outcomes])+.5*max(r['cost'] for r in outcomes)
    return {'parameters':parameters,'settings':settings,'cost':float(cost),'outcomes':outcomes}


if __name__=='__main__':
    initial=json.loads((ROOT/'runs/phase_v20_snapshot_0/best.json').read_text())['parameters']
    candidates=[]
    for stride in [.65,.75,.9]:
        for lift in [.025,.03,.035]:
            for com in [-.014,-.006,.002]:
                p=initial.copy();p[14]=stride;p[5]=lift;p[2]=com;candidates.append(p)
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:results=list(pool.map(trial,candidates))
    results.sort(key=lambda r:r['cost'])
    out=ROOT/'runs/phase_v25_recovery_stride';out.mkdir(parents=True,exist_ok=True)
    (out/'best.json').write_text(json.dumps(results[0],indent=2));(out/'all.json').write_text(json.dumps(results,indent=2))
    for r in results[:5]:print(json.dumps(r),flush=True)
