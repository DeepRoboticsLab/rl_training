"""Independently recalculate released raw positions and per-joint torque proxies."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
BASE=HERE/'assist_release/S10_B1_low_speed_v2_20261206'
reference={r['name']:r for r in csv.DictReader((BASE/'summary.csv').open())}
rows=[]
for path in sorted((BASE/'raw').iterdir()):
    if not path.is_dir():continue
    phase={r['phase']:float(r['wall_time']) for r in csv.DictReader((path/'phases.csv').open())}
    start=phase['cmd_on_sim']
    data=list(csv.DictReader((path/'sim.csv').open()))
    window=[r for r in data if start-1e-6<=float(r['sim_time'])<=start+10.+1e-9]
    if not window:raise ValueError(path)
    first,last=window[0],window[-1]
    x0,y0,yaw0=map(float,[first['base_x'],first['base_y'],first['yaw']])
    dxw=float(last['base_x'])-x0;dyw=float(last['base_y'])-y0
    yaw= [float(r['yaw']) for r in window]
    unwrap=yaw0;previous=yaw0
    for value in yaw[1:]:
        delta=value-previous;unwrap+=math.atan2(math.sin(delta),math.cos(delta));previous=value
    joint=[math.sqrt(statistics.mean(float(r[f'tau{i}'])**2 for r in window)) for i in range(16)]
    command=dict(line.strip().split('=',1) for line in (path/'cmd_applied.txt').read_text().splitlines() if '=' in line)
    input_scales=[float(command.get(k,0.)) for k in ['input_scale_fwd','input_scale_side','input_scale_yaw']]
    row={'name':path.name,'condition':command['condition'],'input_scales':input_scales,'samples':len(window),'duration_s':float(last['sim_time'])-float(first['sim_time']),
        'dx':math.cos(yaw0)*dxw+math.sin(yaw0)*dyw,'dy':-math.sin(yaw0)*dxw+math.cos(yaw0)*dyw,'dyaw':unwrap-yaw0,
        'joint_torque_rms_nm':joint,'max_abs_roll':max(abs(float(r['roll'])) for r in window),
        'max_abs_pitch':max(abs(float(r['pitch'])) for r in window),
        'csv_sha256':hashlib.sha256((path/'sim.csv').read_bytes()).hexdigest()}
    if path.name in reference:
        row['max_displacement_error_vs_released_summary']=max(abs(row[k]-float(reference[path.name][k])) for k in ['dx','dy','dyaw'])
    rows.append(row)
groups={}
for axis,key in [('X','dx'),('Y','dy'),('YAW','dyaw')]:
    axis_index=['X','Y','YAW'].index(axis)
    selected=[r for r in rows if r['condition']==axis and abs(r['input_scales'][axis_index]-.05)<1e-9]
    values=[r[key] for r in selected]
    groups[axis]={'n':len(values),'displacement_mean':statistics.mean(values),'displacement_std':statistics.pstdev(values),'net_per_second':statistics.mean(values)/10.,'names':[r['name'] for r in selected]}
report={'release_zip_sha256':hashlib.sha256((HERE/'assist_release.zip').read_bytes()).hexdigest(),
    'raw_trials_recalculated':len(rows),'rows':rows,'primary_groups':groups,
    'max_summary_displacement_error':max(r.get('max_displacement_error_vs_released_summary',0.) for r in rows),
    'qualification':'Recalculated author-provided trajectories, not a new ROS simulation. Declared discarded startup failures are not validated by these selected trials.',
    'temperature_measured':False}
(HERE/'assist_raw_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
