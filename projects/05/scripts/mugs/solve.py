from common import *
from world import World,HZ,SUB,path,cooked
from adapt import commands
import time

def solve(folder,mode,recipe=None,last=983,extend=0,audit=False,custom=None,overrides=None):
    tm=time.monotonic()
    f=Path(folder);f.mkdir(exist_ok=True,parents=True)
    if (f/'states.npz').exists():raise FileExistsError(f)
    par=load(J/'world.json');par.update(overrides or {});layout=load(J/'layout.json')
    q0,u=commands(mode,recipe)
    if custom is not None:u=np.asarray(custom,float)
    elif mode=='rest':u=np.tile(q0,(120,1))
    else:u=u[:last]
    if extend:u=np.vstack([u,np.tile(u[-1],(extend,1))])
    q,tcp,drivers=path(q0,u,par)
    env=World(par)
    obs=env.reset(layout,q0,f/'construction.usdc' if audit else None)
    p=[obs['pose']];w=[obs['contacts']];b=env.engine
    vel=[b.body.get_velocities()[b.order]]
    if audit:cooked(b,f)
    try:
        for t in drivers[1:]:
            w.append(env.advance(t,detail=True));p.append(env.state)
            vel.append(b.body.get_velocities()[b.order])
    finally:env.close()
    p=np.asarray(p);w=np.asarray(w,'f4')
    assert np.isfinite(p).all()
    np.savez_compressed(f/'states.npz',pose=p[::SUB],q=q,commands=u,tcp=tcp,t=np.arange(len(q))/30)
    np.savez_compressed(f/'substeps.npz',pose=p,imp=w,t=np.arange(len(p))/HZ,vel=vel,settle=b.settle,
                        points=np.asarray(env.detail,'f4').reshape(-1,8))
    info=dict(mode=mode,params=par,layout=layout,adapter=recipe,episode_frames=len(q)-extend,extension=extend,substeps=SUB,
              elapsed_s=time.monotonic()-tm,parts=env.parts,contact_cols='step a b impulse_norm_Ns separation_m x_m y_m z_m')
    dump(f/'config.json',info)
    print('SOLVE',f.name,len(q),round(info['elapsed_s'],2),'max Z',np.round(p[:,:3,2].max(0)*1e3,1),
          'end XY',np.round(p[-1,:3,:2].ravel()*1e3,1),'impulse pairs',w.sum(0)[:3,3:7].round(2).ravel(),flush=True)
    return p,w
