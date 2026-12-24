"""Rebuild with the same starts and stream one command at a time."""
from world import World,HZ,SUB
from common import *
from adapt import commands
from solve import solve

def online(target,dest):
    z=np.load(target/'states.npz');raw=np.load(target/'substeps.npz');env=World()
    p=z['pose'];u=z['commands'];q=z['q'];M=raw['imp']
    obs=env.reset(load(J/'layout.json'),q[0])
    max_mm=max_q=max_J=0.
    np.testing.assert_array_equal(p[0],obs['pose'])
    try:
        for i,a in enumerate(u,1):
            obs=env.step(a)
            max_mm=max(max_mm,float(abs(p[i,:,:3]-obs['pose'][:,:3]).max())*1000)
            max_q=max(max_q,float(abs(p[i,:,3:]-obs['pose'][:,3:]).max()))
            max_J=max(max_J,float(abs(M[(i-1)*SUB+1:i*SUB+1].sum(0)-obs['contacts']).max()))
            np.testing.assert_allclose(q[i],obs['q'],atol=1e-9,rtol=0.)
    finally:env.close()
    result=dict(samples=len(p),max_abs_component_mm=max_mm,max_abs_quat=max_q,max_abs_impulse_Ns=max_J)
    dump(dest/'online.json',result)
    if max_mm!=0. or max_q!=0. or max_J>1e-6:raise ValueError(result)
    print('ONLINE MATCH',result,flush=True)
def verify(root,target,branches=True,recipe=None):
    online(target,root)
    if not branches:return
    a=np.load(target/'substeps.npz')
    report={}
    for mode,branch in [('hold',665),('open',99)]:
        f=root/mode;solve(f,mode,recipe if recipe is not None else load(J/'demo.json'))
        b=np.load(f/'substeps.npz')
        end=branch*SUB+1
        eq={}
        for field in ['pose','vel','imp']:
            eq[field]=np.array_equal(a[field][:end],b[field][:end])
        assert all(eq.values())
        report[mode]=dict(prefix_through=branch,exact=eq)
    dump(root/'controls.json',report)
    print('INTERVENTIONS',report,flush=True)
