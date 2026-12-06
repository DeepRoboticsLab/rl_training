"""Exact scenario reconstruction for the recorded cpu_eval CLI parameters."""
import numpy as np


def scenarios(seed_offset,random_cases):
    rows=[('nominal',None),('load3kg',{'seed':36062,'payload_kg':3.,'noise':True,'com_offset':[0.,.02,0.]}),
        ('push3kg',{'seed':36063,'payload_kg':3.,'noise':True,'pushes':[[10.,.12,0.,30.,0.],[20.,.12,30.,0.,0.],[30.,.12,0.,0.,3.]]})]
    for name,physics in rows:
        if physics is not None:physics['seed']+=seed_offset
    rng=np.random.default_rng(47001+seed_offset)
    for i in range(random_cases):
        seed=47001+seed_offset+i
        rows.append((f'unseen_{seed}',{'seed':seed,'payload_kg':float(rng.uniform(0.,3.)),
            'noise':True,'com_offset':[float(rng.uniform(-.01,.01)),float(rng.uniform(-.025,.025)),0.],
            'pushes':[[float(t),.12,float(rng.choice([-30.,0.,30.])),float(rng.choice([-30.,0.,30.])),float(rng.choice([-3.,0.,3.]))] for t in [12.,27.,43.]]}))
    return [{'name':name,'physics':physics} for name,physics in rows]
