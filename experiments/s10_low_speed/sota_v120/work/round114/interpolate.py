"""Conservative native-weight backtracking after ablation; no output limiter."""
import argparse
import copy
import hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--alpha',type=float,required=True);p.add_argument('--tag',required=True)
    p.add_argument('--trained',default=str(ROOT/'runs/round114_combined/model_199.pt'));a=p.parse_args()
    assert 0.<a.alpha<1.
    base_path=ROOT/'runs/round114_coverage/initial.pt';trained_path=Path(a.trained)
    base=torch.load(base_path,map_location='cpu',weights_only=False)
    trained=torch.load(trained_path,map_location='cpu',weights_only=False);cp=copy.deepcopy(trained)
    for name,value in cp['actor_state_dict'].items():
        if name.startswith('mlp.'):
            value.copy_(base['actor_state_dict'][name]+a.alpha*(trained['actor_state_dict'][name]-base['actor_state_dict'][name]))
        elif not name.startswith('distribution.'):
            assert torch.equal(value,base['actor_state_dict'][name]),name
    cp.update(native_weight_interpolation_alpha=a.alpha,
        interpolation_base_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
        interpolation_trained_sha256=hashlib.sha256(trained_path.read_bytes()).hexdigest(),
        publication_hold=True)
    cp['deployment_metadata']=dict(cp['deployment_metadata'])
    cp['deployment_metadata']['native_weight_interpolation_alpha']=str(a.alpha)
    out=ROOT/'runs'/a.tag;out.mkdir(parents=True,exist_ok=True);torch.save(cp,out/'candidate.pt')
    print(str(out/'candidate.pt'))
