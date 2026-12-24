"""Isaac bridge for a measured isolation solve and a second-clock contact check."""
from pathlib import Path
import sys
from experiments.io import load,sha,write
from v15 import worker as base
from v11.worker import adapter

original=base.perform
PIN=sha(Path(__file__))

def perform(task,req):
    if req['action']!='paired':return original(task,req)
    if req['worker16']!=PIN or sha(Path(__file__))!=PIN:
        raise ValueError('Worker changed')
    q=req['settings']
    if set(q)!={'isolated','candidates','scale'} or q['isolated'] is not True or len(q['candidates'])!=1:
        raise ValueError('Expected one complete unmodified isolation screen')
    out=Path(req['out'])
    step=original(task,dict(req,action='screen',settings=dict(q,inspect=True)))
    from v11 import strict
    from v13 import solver
    from v15.screen import engine
    import numpy as np
    mod=adapter(task)
    ep=req['episode']
    with engine(task,mod,ep) as (_,read):
        params=read(q['candidates'][0]['model'])
    key='recipe.json' if task==39 else 'config.json'
    write(out/key,dict(params={'offset':params['offset']}))
    sub=2*strict.STEPS[task]
    targets=solver.target_sequence(task,mod,ep,out,sub)
    data=solver.integrate(task,out,30*sub,'replay',targets)
    pad=strict.FINGERS[task]
    fk=strict.delta(data['kinematic'],targets)
    fingers=strict.delta(data['pose'][:,pad:pad+4],targets[:,:4])
    with np.load(out/'screen.npz',allow_pickle=False) as z:screen=z['pose'][:,0].astype(float)
    fine=data['pose'][::sub].copy()
    convergence=solver.difference(task,screen,fine.astype(float))
    np.savez_compressed(out/'finer.npz',pose=fine,hz=np.int64(30*sub))
    write(out/'paired.json',dict(fk=fk,pads=fingers,rate=30*sub,comparison=convergence))
    print('PAIRED',out.name,convergence['status'],flush=True)
    return dict(traces={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},worker16=PIN)

if __name__=='__main__':
    from unittest.mock import patch
    box=Path(sys.argv[1])
    with patch.object(base,'perform',perform):
        write(box/'reach.json',dict(worker16=PIN))
        base.work(box,int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
