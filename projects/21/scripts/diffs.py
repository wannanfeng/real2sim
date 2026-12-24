"""Report commanded, executed and measured differences, plus exact upstream identity."""
from audit import *
def delta(f,g):
    x,y=(np.load(p/'states.npz')for p in [f,g])
    n=min(len(x['q']),len(y['q']));ix=np.arange(n)
    a=x['commands'][:n-1];b=y['commands'][:n-1]
    mat=abs(a-b)>1e-11
    def spans(z):
        starts=np.flatnonzero(np.diff(np.r_[0,z])==1);ends=np.flatnonzero(np.diff(np.r_[z,0])==-1)
        return [list(map(int,p))for p in zip(starts,ends)]
    ch=np.flatnonzero(mat.any(0)).tolist();windows=spans(mat.any(1))
    prefix=windows[0][0]if windows else n-1
    try:agree=same(f,g,prefix)
    except AssertionError:agree=False
    def physical(z):
        p=z['pose'][:n,:,0:3]
        return np.sum((p[:,[4,6]]-p[:,[3,5]])*z['tcp'][:n,:,:3,0],axis=-1)*1000.-5.26
    tx=x['tcp'][:n];ty=y['tcp'][:n]
    d=np.linalg.norm(tx[:,:,:3,3]-ty[:,:,:3,3],axis=2)*1e3
    r=np.degrees(Rot.from_matrix((tx[:,:,:3,:3]@np.swapaxes(ty[:,:,:3,:3],-1,-2)).reshape(-1,3,3)).magnitude()).reshape(n,2)
    g0=physical(x);g1=physical(y)
    def vmax(a):
        return [dict(mm_or_deg=value(np.abs(col).max()),frame=int(np.argmax(abs(col))),rms=value(np.sqrt(np.mean(col**2))))for col in a.T]
    return dict(parent=g.name,columns=ch,row_intervals=windows,prefix_steps=prefix*8,prefix_exact=bool(agree),position_mm=vmax(d),angle_deg=vmax(r),physical_gap_mm=vmax(g0-g1),
        gap_minus_recorded_mm=vmax(g0-np.load(W/'obs.npz')['q'][:n,[6,13]]*2000*TRAVEL),arm_outside_budget=int((d>[16.01,22.01]).sum()),
        q_velocity=np.max(np.abs(np.diff(x['q'],axis=0)*30),axis=0),q_accel=np.max(np.abs(np.diff(x['q'],axis=0,n=2)*900),axis=0),within_limits=bool(((a>=LIMITS[:,0])&(a<=LIMITS[:,1])).all()))
def comparison(f,alt):
    d=delta(alt,f)
    p,a=[np.load(k/'substeps.npz')for k in (f,alt)];j=slice(165*8,378*8)
    def behavior(z):
        q=z['pose'];r=rotation(q[j,1]);m=imp=z['imp']
        rise=1000*q[j,1,2]+52.5*r[:,2,2]
        return dict(gripper_first_touch=first(m[:,1,5:7].sum(1)>1e-7),right_dual_steps=int(np.all(m[j,1,5:7]>1e-7,axis=1).sum()),peak_tube_mid_z_mm=value(rise.max()),ending_tube_tip_mm=q[-1,1,:3]*1000)
    assert d['prefix_exact']and d['columns']==[13]and d['prefix_steps']==120*8
    return dict(open_vs_standard=d,standard=behavior(p),open=behavior(a),first_pose_change=first(np.any(p['pose']!=a['pose'],axis=(1,2))),first_A_change=first(np.any(p['pose'][:,1]!=a['pose'][:,1],axis=1)))
if __name__=='__main__':
    dump(D/'control.json',dict(measured=delta(D/'final',D/'baseline/measured'),parent=delta(D/'final',D/'c3')))
    dump(D/'intervention.json',comparison(D/'final',D/'open'))
    dump(D/'repeat_check.json',{k:same(D/'final',D/k)for k in ['repeat','c4']})
