"""Replay the frozen589 model without PyTorch, IsaacLab, ROS or robot access."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'round112')]
from mujoco_validate import simulate
from recovery_bridge import RecoveryBridge


def main():
    assert importlib.util.find_spec('torch') is None,'Use a separate CPU environment without torch'
    assert importlib.util.find_spec('isaaclab') is None,'Use a separate CPU environment without IsaacLab'
    policy=ROOT/'artifacts/round120_selected/policy.onnx'
    xml=ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'
    results=[]
    for index,command in enumerate([[.05,0.,0.],[0.,.05,0.],[0.,0.,.05]]):
        metrics,trace=simulate(str(xml),'',command,60.,actor=RecoveryBridge(policy))
        mean=trace[trace[:,0]>=10.,1:4].mean(0)
        assert not metrics['fall_detected'] and mean[index]>.01,(metrics,mean)
        results.append({'command':command,'mean_velocity':mean.tolist(),'fall_detected':metrics['fall_detected']})
    conditions=json.loads((ROOT/'results/round120_final/y/conditions.json').read_text())
    physics=next(r['physics'] for r in conditions['scenarios'] if r['name']=='load3kg')
    metrics,trace=simulate(str(xml),'',[0.,.05,0.],60.,actor=RecoveryBridge(policy),physics=physics)
    expected=np.load(ROOT/'results/round120_final/y/candidate_load3kg.npy')
    error=float(np.abs(trace-expected).max());assert error<1e-10,error
    result={'no_torch_or_isaac':True,'three_nominal_axes':results,'same_loaded_trace_max_error':error,
        'official_acceptance':False,'physical_temperature_measured':False}
    out=ROOT/'verification';out.mkdir(exist_ok=True)
    (out/'portable_cpu.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
