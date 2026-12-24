"""Independent unit tests with initial conditions specified once before gravity, separate from the demonstration."""
from solve import *
def run(out,rec):
    out.mkdir(exist_ok=True)
    initial=load(HERE/'layout.json')
    summary={}
    for label,xy in [('aligned',np.zeros(2)),('edge',np.array([18.25,0.])),('side',np.array([0.,18.5]))]:
        layout=np.asarray(poses(initial))
        for i,slot in [(1,2),(2,3)]:
            layout[i,:3,:3]=layout[0,:3,:3]
            layout[i,:3,3]=layout[0,:3,3]+layout[0,:3,:3]@np.r_[WELLS[slot]+xy,58.]*.001
        q0=np.load(W/'obs.npz')['q'][0]
        p,imp=solve(out/label,'custom',layout=layout.tolist(),custom=np.tile(q0,(48,1)))
        r=rotation(p[:,0]);rx=(p[:,1:3,:3]-p[:,:1,:3])@r*1e3
        axis=(np.swapaxes(r,-1,-2)[:,None]@rotation(p[:,1:3]))[...,2]
        summary[label]=dict(final_tip_mm=rx[-1],min_z_mm=rx[:,:,2].min(0),peak_impulse_Ns=imp[:,0,1:3].max(0),final_tilt_deg=np.degrees(np.arccos(np.clip(axis[-1,:,2],-1,1))))
        dump(out/'probe.json',summary)
