"""Restore archived continuation into an empty Linux training workspace.

Official repos and the Isaac-enabled Python environment must already exist.
This creates links to those repos and never edits their factory policy files.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import torch

p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--rl_training',required=True)
p.add_argument('--sdk_deploy',required=True);p.add_argument('--python',required=True);p.add_argument('--ld_preload')
a=p.parse_args();root=Path(__file__).resolve().parent.parent;target=Path(a.output).resolve()
if target.exists() and any(target.iterdir()):raise RuntimeError('Choose an empty output directory')
target.mkdir(exist_ok=True,parents=True)
for name,path in [('rl_training',a.rl_training),('sdk_deploy',a.sdk_deploy)]:
    source=Path(path).resolve();assert source.is_dir(),source
    os.symlink(source,target/name,target_is_directory=True)
for source in (root/'source_code').rglob('*'):
    if not source.is_file():continue
    rel=source.relative_to(root/'source_code');dest=target/rel;dest.parent.mkdir(exist_ok=True,parents=True)
    if source.suffix in ['.py','.sh','.json','.hpp','.cpp']:
        text=source.read_text(encoding='utf-8-sig').replace('<WORKSPACE>',str(target))
        dest.write_text(text)
    else:shutil.copy2(source,dest)
training=root/'training'
def copy(source,relative):
    dest=target/relative;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(source,dest)
copy(training/'v110_parent.pt','runs/round109_eligible/candidate.pt')
copy(training/'v110_policy_jit.pt','artifacts/round109_eligible/policy_jit.pt')
copy(training/'critic_parent_1079.pt','runs/round89_factory_phase_official_dt002/model_1079.pt')
copy(training/'reference_y_metrics.json','results/round110_final_y/metrics.json')
copy(training/'original_phase_parameters.json','artifacts/phase_v59_full/phase_parameters.json')
for source in (training/'datasets').rglob('*'):
    if source.is_file():copy(source,Path('datasets')/source.relative_to(training/'datasets'))
python=Path(a.python).resolve();prefix=python.parent.parent
lines=['#!/usr/bin/env bash','set -euo pipefail',f'export CONDA_PREFIX={shlex.quote(str(prefix))}',
    'export PATH="$CONDA_PREFIX/bin:$PATH"','export ACCEPT_NVIDIA_EULA=YES','export OMNI_KIT_ACCEPT_EULA=YES',
    'export PYTHONUNBUFFERED=1','export OMP_NUM_THREADS=4']
if a.ld_preload:lines.append('export LD_PRELOAD='+shlex.quote(a.ld_preload)+'${LD_PRELOAD:+:$LD_PRELOAD}')
lines += ['cd '+shlex.quote(str(target/'rl_training')), 'exec '+shlex.quote(str(python))+' "$@"']
(target/'run_remote.sh').write_text('\n'.join(lines)+'\n')
print(json.dumps({'workspace':str(target),'next':'bash '+str(target/'round112/launch_robust_rl.sh'),
    'actor_source':'exact archived v110 native weights; critic1079; fresh optimizer',
    'BC_prior_rows':'losslessly archived training partition only'},indent=2))
