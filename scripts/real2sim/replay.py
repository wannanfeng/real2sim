from common import *
from press_env import World,HZ,SUB,path
from adapt import commands,return_home

def solve(folder,mode='replay',recipe=None,params=None,extend=True,custom=None,layout=None):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'states.npz').exists():raise FileExistsError(folder)
    par=params or load(J/'world.json')
    initial=layout or load(J/'layout.json')
    rec=recipe or load(J/'demo.json')
    q0,a=commands(mode,rec)
    if custom is not None:a=np.asarray(custom,dtype=float);extend=False
    n=len(a)+1
    if extend:a=return_home(a,q0)
    env=World(par)
    q,T,u=path(q0,a,par)
    first=env.reset(initial,q0,folder/'construction.usdc')
    p=[first['pose']];imp=[first['contacts']]
    try:
        for target in u[1:]:
            mat=env.advance(target)
            p.append(env.state);imp.append(mat)
    finally:env.close()
    p=np.stack(p);imp=np.array(imp,dtype='f4')
    x=strokes(p);assert np.isfinite(p).all()
    dump(folder/'config.json',dict(mode=mode,params=par,layout=initial,adapter=rec,episode_frames=n,extension=len(q)-n))
    dump(folder/'switches.json',dict(events=env.switch.events,releases=env.switch.releases))
    np.savez_compressed(folder/'states.npz',pose=p[::SUB],tcp=T,commands=a,q=q,t=np.arange(len(q))/30)
    np.savez_compressed(folder/'substeps.npz',pose=p,imp=imp,stroke=x,t=np.arange(len(p))/HZ)
    print('SOLVE',folder.name,[(round(i/8,2),j) for i,j in env.switch.events],x.max(0).round(2),
          'drift',np.linalg.norm(p[:,:3,:2]-p[0,:3,:2],axis=2).max(0).round(5)*1000,flush=True)
    return p,x,imp
