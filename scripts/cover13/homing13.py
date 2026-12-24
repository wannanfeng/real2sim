"""Separate post-record demonstration. Both arms return to the opening q0 reference."""
from base13 import *
from motion import commands
from validate13 import same
def sequence():
    q0,a=commands()
    t=np.linspace(0,1,91)[1:,None]
    s=t**3*(10-15*t+6*t*t)
    return np.vstack([a,a[-1]+s*(q0-a[-1]),np.tile(q0,(18,1))])
def check_home(f,ref=None):
    ref=D/'final' if ref is None else ref
    same(f,ref,1074)
    z=np.load(f/'states.npz');u=np.load(f/'substeps.npz')
    p=u['pose'][1074*8:,:6]
    moved=np.abs(p[:,:,:3]-p[:1,:,:3])
    assert len(p)==108*8+1 and np.max(moved)<.0001
    assert np.max(u['imp'][1074*8+1:,:6,6:10])<1e-6
    assert np.max(u['imp'][1074*8+1:,:6,11])<1e-6
    q=z['q'];np.testing.assert_array_equal(q[-1],q[0])
    return dict(reference='first recorded follower position, not an official measured home tolerance',
       matched_physics_prefix_through=1074,sim_only_frames=[1075,1182],
       max_object_drift_mm=np.max(np.linalg.norm(moved,axis=2))*1e3,final_q_error=np.max(np.abs(q[-1]-q[0])),
       final_tcp_delta_mm=(np.linalg.norm(z['tcp'][-1,:,:3,3]-z['tcp'][0,:,:3,3],axis=1)*1e3).tolist())
def run_home(f,app):
    from simulate import solve
    from scene13 import export
    from render13 import capture
    solve(f,mode='home',custom=sequence())
    report=check_home(f)
    dump(f/'home.json',report)
    print('AUDIT HOME',report,flush=True)
    export(f)
    capture(app,f,views=('wide','profile'),begin=1044)
