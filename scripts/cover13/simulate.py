"""Continuous replay by target interpolation at 240 Hz. Never writes dynamic body poses."""
from base13 import *
from motion import commands
from environment import World,path
def solve(folder,mode='replay',recipe=None,params=None,custom=None,layout=None,stop=None):
    f=Path(folder);f.mkdir(exist_ok=True,parents=True)
    if (f/'states.npz').exists():raise FileExistsError(f)
    par=params or load(HERE/'world.json')
    initial=layout if layout is not None else load(HERE/'layout.json')
    rec=recipe if recipe is not None else load(HERE/'recipe.json')
    q0,a=commands(mode,rec,custom)
    if stop is not None:a=a[:stop]
    env=World(par);q,T,u=path(q0,a,par)
    try:
        first=env.reset(initial,q0,f/'construction.usdc')
        p=[first['pose']];imp=[first['contacts']];vel=[first['velocity']]
        dump(f/'collision.json',env.engine.physics)
        settle=np.stack(env.engine.settle)
        for target in u[1:]:
            mat=env.advance(target)
            p.append(env.state);imp.append(mat);vel.append(env.velocity())
    finally:env.close()
    p=np.stack(p);imp=np.array(imp,dtype='f4')
    if not np.isfinite(p).all():raise RuntimeError('nonfinite poses')
    dump(f/'config.json',dict(mode=mode,params=par,layout=initial,adapter=rec if mode not in ('direct','measured','custom') else None,frames=len(q),object_order=NAMES))
    np.savez_compressed(f/'states.npz',pose=p[::SUB],tcp=T,commands=a,q=q,t=np.arange(len(q))/30)
    np.savez_compressed(f/'substeps.npz',pose=p,imp=imp,velocity=vel,settle=settle,contacts=np.array(env.points).reshape(-1,10),t=np.arange(len(p))/HZ)
    xyz=p[:,:6,:3]*1e3
    print('SOLVE',f.name,'peak rim z',xyz[:,:3,2].max(0).round(1),'block drifts',np.linalg.norm(xyz[:,3:]-xyz[0,3:],axis=2).max(0).round(1),'final cups',xyz[-1,:3].round(1).tolist(),flush=True)
    return p,imp
