"""Copy S10 MJCF assets from this repository's initialized submodule."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
source=root.parents[1]/'deep_robotics_model/S10/mjcf'
if not (source/'S10.xml').is_file():
    raise SystemExit('Run git submodule update --init --recursive from the repository root first.')
shutil.copytree(source,root/'assets/mjcf',dirs_exist_ok=True)
print(root/'assets/mjcf/S10.xml')
