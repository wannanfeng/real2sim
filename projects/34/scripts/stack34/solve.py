from common import *
from world import World,HZ,SUB,path
from actions import commands
import time
def solve(folder,mode,rec=None,custom=None,limit=None,detail=False):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    if (folder/'states.npz').exists():raise FileExistsError(folder)
    par=load(J/'world.json');layout=load(J/'layout.json')
    q0,a=commands(mode,rec) if custom is None else (np.load(W/'obs.npz')['q'][0],np.asarray(custom,float))
    if limit:a=a[:limit]
    start=time.monotonic();env=World(par)
    q,T,u=path(q0,a,par)
    first=env.reset(layout,q0,folder/'construction.usdc')
    b=env.engine
    np.savez_compressed(folder/'body.npz',mass=b.body.get_masses()[b.order],inertia=b.body.get_inertias()[b.order],first_substep=b.before,settled=first['pose'])
    p=[first['pose']];imp=[first['contacts']];velocity=[b.body.get_velocities()[b.order]]
    contact_start=((len(q)-1)*SUB if mode=="probe" else max(0,len(q)-161)*SUB if mode=="trial" else 0)
    try:
        for target in u[1:]:
            mat=env.advance(target,contacts=(env.n>=contact_start),detail=detail)
            p.append(env.state);imp.append(mat);velocity.append(b.body.get_velocities()[b.order])
    finally:env.close()
    p=np.stack(p);imp=np.array(imp,dtype='f4');velocity=np.stack(velocity)
    assert np.isfinite(p).all()
    dump(folder/'config.json',dict(mode=mode,params=par,layout=layout,adapter=rec,frames=len(q),contact_start_step=contact_start+1,names=NAMES+['table','shell'],elapsed_s=time.monotonic()-start))
    np.savez_compressed(folder/'states.npz',pose=p[::SUB],tcp=T,commands=a,q=q,t=np.arange(len(q))/30)
    np.savez_compressed(folder/'substeps.npz',pose=p,imp=imp,vel=velocity,t=np.arange(len(p))/HZ,contact_valid=np.arange(len(p))>contact_start)
    if detail:np.savez_compressed(folder/'contact.npz',points=np.asarray(env.touch,dtype='f4'))
    print('SOLVE',folder.name,'f',len(q),'seconds',round(time.monotonic()-start,2),'board end',np.round(p[-1,0,:3]*1000,1),'max Z',np.round(p[:,:10,2].max(0)*1000,1),'end',np.round(p[-1,:10,2]*1000,1),flush=True)
    return p,imp
