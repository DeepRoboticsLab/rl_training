"""Verify inheritance, frozen modules and paired ablation configuration."""
import hashlib
import json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent

if __name__=='__main__':
    torch.set_num_threads(2);result={};reference=None
    for variant in ['coverage','smooth','combined']:
        folder=ROOT/'runs'/('round114_'+variant)
        if not(folder/'model_199.pt').exists():continue
        first=torch.load(folder/'initial.pt',map_location='cpu',weights_only=False)['actor_state_dict']
        last=torch.load(folder/'model_199.pt',map_location='cpu',weights_only=False)['actor_state_dict']
        if reference is None:reference=first
        paired=max(float((first[k]-reference[k]).abs().max()) for k in first)
        assert paired==0.,(variant,paired)
        frozen={prefix:max(float((last[k]-first[k]).abs().max()) for k in first if k.startswith(prefix))
            for prefix in ['factory.','forward_actor.','eligibility.']}
        assert max(frozen.values())==0.,frozen
        assert all(bool(v.isfinite().all()) for v in last.values())
        result[variant]={'initial_actor_difference_across_ablations':paired,'frozen_module_max_errors':frozen,
            'native_old_columns_max_update':float((last['mlp.0.weight'][:,:66]-first['mlp.0.weight'][:,:66]).abs().max()),
            'new_torque_columns_initial_max':float(first['mlp.0.weight'][:,66:].abs().max()),
            'new_torque_columns_trained_max':float(last['mlp.0.weight'][:,66:].abs().max()),
            'all_final_actor_parameters_finite':True,
            'command_coverage_last_rollout':json.loads((folder/'command_coverage.json').read_text()),
            'environment_sha256':hashlib.sha256((folder/'env.yaml').read_bytes()).hexdigest(),
            'initialization':json.loads((folder/'initialization.json').read_text()),
            'policy_updates':180,'critic_warmup_updates':20,'num_envs':256,'seed':264114}
    assert len(result)==3,'All three ablations must finish before this receipt is final'
    assert len({v['environment_sha256'] for v in result.values()})==1,'Training environment configs differ'
    (ROOT/'round114/training_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
