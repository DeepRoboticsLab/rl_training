import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from validate_exported_policy import trial

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--output',required=True)
    p.add_argument('--duration',type=float,default=600.);p.add_argument('--timestep',type=float,default=.002)
    args=p.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    pushes=[]
    for i,t in enumerate(range(10,int(args.duration)-4,20)):
        sign=1 if i%2==0 else -1
        pushes.append([float(t),.12,30.*sign if i%3==0 else 0.,30.*sign if i%3==1 else 0.,3.*sign if i%3==2 else 0.])
    cases=[('long_nominal',None),('long_load_com_plus',{'seed':9098,'payload_kg':3.,'com_offset':[0.,.02,0.],'noise':True}),
           ('long_load_com_minus',{'seed':9098,'payload_kg':3.,'com_offset':[0.,-.02,0.],'noise':True}),
           ('long_repeated_push',{'seed':9097,'payload_kg':3.,'noise':True,'pushes':pushes})]
    tasks=[(args.policy,name,[0.,.05,0.],physics,args.duration,args.timestep,False,args.output) for name,physics in cases]
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(trial,tasks))
    report={'args':vars(args),'cases':results,'summary':{
        'fall_count':sum(r['candidate']['fall_detected'] for r in results),
        'direction_success':sum(r['direction_pass'] for r in results)/len(results),
        'torque_ratio_max':max(r['torque2_ratio'] for r in results),
        'maximum_joint_rms_ratio':max(r['maximum_joint_rms_ratio'] for r in results)}}
    (output/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['summary']))
    for r in results:print(r['name'],r['candidate'],flush=True)
