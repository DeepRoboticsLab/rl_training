"""Quantify body motion and retain raw recordings for gait quality review."""
import json
from pathlib import Path
import numpy as np
import argparse
from mujoco_validate import simulate
from phase_onnx_bridge import PhaseOnnxBridge
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--tag',default='v43');args=parser.parse_args()
OUTPUT=ROOT/'results'/f'gait_quality_v28_{args.tag}';OUTPUT.mkdir(parents=True,exist_ok=True)
SCENARIOS=[('nominal',None),('load3kg',{'seed':9098,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True}),
    ('push3kg',{'seed':9097,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]})]
results=[]
for tag in ['v28',args.tag]:
    policy=ROOT/'artifacts'/f'phase_{tag}_full/policy.onnx'
    for name,physics in SCENARIOS:
        base=OUTPUT/f'{tag}_{name}'
        actor=PhaseOnnxBridge(policy)
        metrics,trace=simulate(str(ROOT.parent/'assets/mjcf/S10.xml'),'',
            [0.,.05,0.],duration=40.,actor=actor,physics=physics,diagnostics_path=base.with_suffix('.npz'),
            video_path=base.with_suffix('.mp4') if name=='nominal' else None)
        np.save(base.with_suffix('.npy'),trace)
        samples=np.load(base.with_suffix('.npz'))['samples'];samples=samples[samples[:,0]>10.]
        g=samples[:,26:29];roll=np.arctan2(-g[:,1],-g[:,2]);pitch=np.arctan2(g[:,0],np.linalg.norm(g[:,1:],axis=1))
        steady=trace[trace[:,0]>10.]
        row={'policy':tag,'scenario':name,'metrics':metrics,'velocity_std':steady[:,1:4].std(0).tolist(),
             'reverse_y_fraction':float((steady[:,2]<0).mean()),'roll_rms_deg':float(np.sqrt(np.mean(roll**2))*180/np.pi),
             'pitch_rms_deg':float(np.sqrt(np.mean(pitch**2))*180/np.pi),'height_std_mm':float(steady[:,6].std()*1000),
             'roll_5_95_deg':(np.quantile(roll,[.05,.95])*180/np.pi).tolist(),
             'pitch_5_95_deg':(np.quantile(pitch,[.05,.95])*180/np.pi).tolist()}
        results.append(row);print(json.dumps(row),flush=True)
(OUTPUT/'quality.json').write_text(json.dumps(results,indent=2))
