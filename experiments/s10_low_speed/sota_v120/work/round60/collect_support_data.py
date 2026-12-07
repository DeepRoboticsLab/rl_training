"""Normal flat-ground support examples independent of held-out test seeds."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT))
from phase_onnx_bridge import PhaseOnnxBridge
from mujoco_validate import simulate


def collect(index):
    folder=ROOT/'datasets/round106_support_flat';folder.mkdir(parents=True,exist_ok=True)
    physics=None if index in [0,3] else {'seed':48094+index,'payload_kg':3.,'noise':True,'com_offset':[0.,.02*(-1 if index%2 else 1),0.],
        'pushes':[[12.,.12,30.,-30.,3.],[27.,.12,-30.,30.,-3.],[43.,.12,30.,30.,3.]]}
    command=[0.,.05,0.] if index<3 else [0.,0.,.05]
    r,_=simulate(str(ROOT/'rl_training/deep_robotics_model/S10/mjcf/S10.xml'),'',command,duration=60.,physics=physics,
        actor=PhaseOnnxBridge(ROOT/'artifacts/round103_balanced/policy.onnx'),diagnostics_path=folder/f'case_{index}.npz')
    return {'index':index,'physics':physics,'command':command,'metrics':r}


if __name__=='__main__':
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:rows=list(pool.map(collect,range(6)))
    (ROOT/'datasets/round106_support_flat/manifest.json').write_text(json.dumps(rows,indent=2))
    print('SUPPORT_FLAT_COLLECTED',len(rows),'falls',sum(r['metrics']['fall_detected'] for r in rows),flush=True)
