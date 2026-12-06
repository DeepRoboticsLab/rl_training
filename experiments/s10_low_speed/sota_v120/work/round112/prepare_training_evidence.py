"""Losslessly compact the exact BC training rows and parent checkpoints."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent.parent;out=ROOT/'round113_training_evidence';out.mkdir(exist_ok=True,parents=True)


def copy(source,name):
    target=out/name;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(source,target)


manifest={}
for folder in ['round82_raw_history','round84_mujoco_history']:
    source=ROOT/'datasets'/folder;original=json.loads((source/'manifest.json').read_text());rows=[]
    for info in original['files']:
        with np.load(source/info['path']) as data:
            keep=data['active']&(((data['robot_id']//5)%5)!=4)
            rows.append(data['observation'][keep])
    values=np.concatenate(rows);assert values.shape[1]==57 and values.dtype==np.float32
    target=out/'datasets'/folder;target.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(target/'pool.npz',observation=values,active=np.ones(len(values),bool),robot_id=np.zeros(len(values),np.int32))
    info={'files':[{'path':'pool.npz'}],'rows':len(values),'columns':57,'lossless_train_row_compaction':True,
        'validation_partition_excluded':True,'order':'original manifest file order, preserving selected row order',
        'original_manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
        'train_values_sha256':hashlib.sha256(values.tobytes()).hexdigest()}
    (target/'manifest.json').write_text(json.dumps(info,indent=2));manifest[folder]=info
    print('PRIOR_COMPACTED',folder,len(values),values.nbytes,flush=True)
    del values,rows
for path,name in [
    ('runs/round112_robust_native_rl/model_300.pt','model_300.pt'),
    ('runs/round112_robust_native_rl/initial.pt','initial.pt'),
    ('runs/round112_robust_native_rl/initialization.json','initialization.json'),
    ('runs/round112_robust_native_rl/env.yaml','env.yaml'),
    ('runs/round112_robust_native_rl/agent.yaml','agent.yaml'),
    ('runs/round89_factory_phase_official_dt002/model_1079.pt','critic_parent_1079.pt'),
    ('results/round110_final_y/metrics.json','reference_y_metrics.json'),
    ('artifacts/phase_v59_full/phase_parameters.json','original_phase_parameters.json'),
    ('artifacts/round109_eligible/policy_jit.pt','v110_policy_jit.pt')]:copy(ROOT/path,name)
cp=torch.load(ROOT/'runs/round109_eligible/candidate.pt',map_location='cpu',weights_only=False)
torch.save(cp,out/'v110_parent.pt')
revisions={}
for name,path in [('rl_training',ROOT/'rl_training'),('sdk_deploy',ROOT/'sdk_deploy'),
    ('deep_robotics_model',ROOT/'rl_training/deep_robotics_model'),('IsaacLab',Path('/home/boomy/robot_rl_ws/external/IsaacLab'))]:
    try:revisions[name]=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    except subprocess.CalledProcessError:revisions[name]='unavailable'
(out/'source_revisions.json').write_text(json.dumps(revisions,indent=2))
versions={}
for name in ['torch','numpy','scipy','mujoco','onnx','onnxruntime','rsl-rl-lib','isaaclab','isaaclab-rl']:
    try:versions[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:versions[name]='see source revision'
(out/'environment.json').write_text(json.dumps({'python':platform.python_version(),'platform':platform.platform(),
    'packages':versions,'cuda':torch.version.cuda,'physics_dt_s':.002,'policy_dt_s':.02,
    'bc_data':manifest,'actor_initial_weight_error':0.},indent=2))
print('TRAINING_EVIDENCE_READY',flush=True)
