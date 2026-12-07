"""Stop only the identified round112 CPU search before a cache-size fix."""
from pathlib import Path
import os
import signal
parent=2893383
command=Path(f'/proc/{parent}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert command.endswith('python -u round112/refine_hard.py '),command
targets=[parent]
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():continue
    try:
        status=(entry/'status').read_text()
        ppid=int(next(line.split()[1] for line in status.splitlines() if line.startswith('PPid:')))
        if ppid==parent:
            cmd=(entry/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            assert 'multiprocessing.spawn' in cmd or 'multiprocessing.resource_tracker' in cmd,cmd
            targets.append(int(entry.name))
    except FileNotFoundError:pass
print('Stopping verified round112 search processes',targets,flush=True)
for pid in targets:os.kill(pid,signal.SIGTERM)
