"""Offline relative pose and engagement checks for every PhysX substep. SI in logs, mm and degrees in tables."""
from tubes import *
import csv
STAGES=[('approach',0,144),('A_pick_R',145,179),('A_inspect',180,377),('A_RL',378,537),('rack_push',538,680),('A_LR',681,769),('A_insert',770,879),('B_pick_L',880,955),('B_LR',956,1039),('B_insert',1040,1219),('withdraw',1220,1310)]
def rel(p,i):
    R=rotation(p[:,0]);Ri=rotation(p[:,i])
    rt=R.transpose(0,2,1)@Ri
    a=rt[:,:,2]
    xyz=(R.transpose(0,2,1)@((p[:,i,:3]-p[:,0,:3])*1e3)[:,:,None])[...,0]
    depth=52-xyz[:,2]
    tilt=np.degrees(np.arccos(np.clip(a[:,2],-1.,1.)))
    yaw=np.degrees(np.unwrap(np.arctan2(rt[:,1,0],rt[:,0,0])))
    dxy=xyz[:,:2,None]-WELLS.T
    den=np.maximum(a[:,2],.15)
    mid=dxy+a[:,:2,None]*(depth-1.5)[:,None,None]/den[:,None,None]
    axial=np.linalg.norm(mid,axis=1)
    k=np.argmin(axial,axis=1);j=np.arange(len(p))
    err=axial[j,k]
    capture=(tilt<35)&(depth>0)&(depth<59)&(err<15.77)
    seat=(tilt<=8)&(depth>=40)&capture
    upright=(tilt<25)&(depth>=30)&capture
    # For collision sanity checks use the SDK surface at the plate. Avoid treating the curved tip as full diameter.
    margin=np.full(len(p),np.nan)
    idx=np.flatnonzero(capture)
    v=mesh(i)[0];R0=15.76864
    for sub in np.array_split(idx,1+len(idx)//100):
        if not len(sub):continue
        pts=v@rt[sub].transpose(0,2,1)+xyz[sub,None]
        inside=(pts[:,:,2]>=49)&(pts[:,:,2]<=52)
        rr=np.linalg.norm(pts[:,:,:2]-WELLS[k[sub],None],axis=2)
        best=np.where(inside,rr,-np.inf).max(1)
        margin[sub]=np.where(best>0,R0-best,np.nan)
    return dict(tip_x=xyz[:,0],tip_y=xyz[:,1],tip_z=xyz[:,2],depth=depth,ax_x=a[:,0],ax_y=a[:,1],ax_z=a[:,2],
        tilt=tilt,twist=yaw,clearance_sampled_mm=margin,well=k+1,axis_offset=err,foot_offset=np.linalg.norm(dxy[j,:,k],axis=1),entered=capture,seated=seat,upright=upright)
def concise(k):
    path=D/k
    z=np.load(path/'substeps.npz');p=z['pose'];imp=z['imp'];v=z['velocity'];rr=rotation(p[:,0])
    print(k)
    for i in [1,2]:
        a=rel(p,i);print(OBJECTS[i],end=' ')
        mask=a['entered']
        begins=np.flatnonzero(np.diff(np.r_[0,mask])==1);ends=np.flatnonzero(np.diff(np.r_[mask,0])==-1)
        print('entries',[(round(b/8,2),round(e/8,2),a['well'][b],round(a['depth'][b:e+1].max(),2)) for b,e in zip(begins,ends)][:10])
        for f in ([855,880,1100,1175,1200,1310]if i==1 else[1130,1140,1160,1175,1195,1220,1310]):
            j=f*8
            if j<len(p):
                print(f,'rack',(p[j,0,:2]*1e3).round(2),round(np.degrees(np.arctan2(rr[j,1,0],rr[j,0,0])),2),'well',a['well'][j],'depth,tilt,offset',np.array([a[key][j] for key in ['depth','tilt','axis_offset','foot_offset']]).round(2))
if __name__=='__main__':
    for s in sys.argv[1:]:concise(s)
