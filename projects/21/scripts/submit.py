"""Save one immutable, pre-declared candidate for the local Isaac job process."""
from tubes import *
import datetime
from motion import commands
from arm21 import YAW21,forward
from station import LIMITS
YAW21[:]=np.deg2rad([.21711709,-.9579204])
def submit(name,parent,why,ik={},preload={},stop=None,mode='trial'):
    root=ROOT/'research/jobs'
    assert not list(root.glob(name+'.*'))
    if parent=='measured':recipe={}
    else:recipe=load(D/parent/'config.json')['adapter']
    for key,v in [('ik',ik),('preload',preload)]:
        for arm,knots in v.items():
            recipe.setdefault(key,{})[str(arm)]=knots
    q0,a=commands(mode,recipe)
    obs=np.load(W/'obs.npz')['q'];params=load(HERE/'world.json')
    t=forward(np.r_[q0[None],a],params['offset'])[0]
    m=forward(obs,params['offset'])[0]
    d=np.linalg.norm(t[:,:,:3,3]-m[:,:,:3,3],axis=-1)*1e3
    r=np.rad2deg(Rot.from_matrix((t[:,:,:3,:3]@np.swapaxes(m[:,:,:3,:3],-1,-2)).reshape(-1,3,3)).magnitude()).reshape(len(t),2)
    print(name,d.max(0).round(3),d.argmax(0),r.max(0).round(4),d[380:551].max(0).round(1))
    if mode=='trial':
        assert (d.max(0)<[16.01,22.01]).all() and r.max()<.01
        assert (a>=LIMITS[:,0]).all() and (a<=LIMITS[:,1]).all()
    req=dict(name=name,mode=mode,parent=parent,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             prediction=why,planned_delta_tcp_mm=d.max(0),rotation_deg=r.max(0),recipe=recipe,stop=stop)
    f=root/(name+'.tmp');dump(f,req);f.rename(f.with_suffix('.json'))
