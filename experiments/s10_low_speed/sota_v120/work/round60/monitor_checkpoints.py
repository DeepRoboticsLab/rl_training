"""Export/independently test checkpoints while the GPU fine-tune continues."""
import json
from pathlib import Path
import subprocess
import sys
import time
import argparse
ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser();parser.add_argument('--run',default='round62_mixed_finetune');parser.add_argument('--tag',default='round62')
parser.add_argument('--targets',type=int,nargs='+',default=[200,400,600,800,999]);parser.add_argument('--factory',action='store_true');args=parser.parse_args()
RUN=ROOT/'runs'/args.run
targets=args.targets
done=set();start=time.monotonic()
while time.monotonic()-start<7200 and len(done)<len(targets):
    for iteration in targets:
        ckpt=RUN/f'model_{iteration}.pt'
        if iteration in done or not ckpt.exists():continue
        # RSL writes checkpoints directly; wait for a stable size before reading.
        old=ckpt.stat().st_size;time.sleep(2.)
        if ckpt.stat().st_size!=old:continue
        tag=f'{args.tag}_{iteration}';out=ROOT/'artifacts'/tag
        print('EXPORTING',tag,flush=True)
        if args.factory:
            export=[sys.executable,str(ROOT/'round60/export_factory_checkpoint.py'),'--checkpoint',str(ckpt),
                '--baseline',str(ROOT/'sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx'),'--output',str(out)]
        else:
            export=[sys.executable,str(ROOT/'round60/export_checkpoint.py'),
                '--checkpoint',str(ckpt),'--teacher',str(ROOT/'artifacts/phase_v59_full/policy_jit.pt'),
                '--teacher_onnx',str(ROOT/'artifacts/phase_v59_full/policy.onnx'),'--output',str(out)]
        subprocess.run(export,check=True)
        subprocess.run([sys.executable,str(ROOT/'round60/cpu_eval.py'),
            '--policy',str(out/'policy.onnx'),'--tag',tag,'--duration','60',
            '--output',str(ROOT/'results'/f'{tag}_cpu')],check=True)
        done.add(iteration)
        (ROOT/'round60/monitor_status.json').write_text(json.dumps({'tested':sorted(done),'last':tag},indent=2))
    time.sleep(15.)
print('MONITOR_FINISHED',sorted(done),flush=True)
