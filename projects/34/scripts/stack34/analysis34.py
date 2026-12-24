"""Scoring-side geometry. No method here is used to drive the simulation."""
from common import *
from geometry import mesh,inner
from scipy.spatial import ConvexHull
def norm(x):return np.linalg.norm(x,axis=-1)
def tilt(r):return np.rad2deg(np.arccos(np.clip(r[...,2,2],-1.,1.)))
def before_runs(mask):
    a=np.flatnonzero(mask)
    return [(int(u[0]),int(u[-1])) for u in np.split(a,np.where(np.diff(a)>1)[0]+1) if len(u)]
def first(mask,h=8):
    i=np.flatnonzero(mask)
    return float(i[0]/h) if len(i) else None
def metrics(p,h=8):
    r=rotation(p);mm=p[...,:3]*1000;out={}
    br=r[:,0].transpose(0,2,1)
    rel=br[:,None]@r
    pos=(br[:,None]@(mm-mm[:,0:1])[...,None])[...,0]
    for i in range(10):
        q=mm[:,i];b=pos[:,i]
        v=mesh(i)[0];corners=v[ConvexHull(v).vertices]
        low=q[:,2]+np.min(r[:,i,2,:]@corners.T,axis=1)
        m=dict(x_mm=q[:,0],y_mm=q[:,1],z_mm=q[:,2],lowest_mm=low,tilt_deg=tilt(r[:,i]),yaw_deg=yaw(r[:,i]),
               drift_mm=norm(q[:,:2]-q[:1,:2]),relative_x_mm=b[:,0],relative_y_mm=b[:,1],relative_z_mm=b[:,2])
        out[i]=m
        if i==0:continue
        k=(i-1)%5
        # In piece coordinates the peg is a vertical line as transformed by the relative rotation.
        piece=rel[:,i]
        axial=piece[:,2,:];dz=axial[:,2]
        clearance=float(np.median(norm(inner(i)))-4.)
        entry=[];wrong=[]
        for j,x in enumerate(SPOTS):
            a=(piece.transpose(0,2,1)@(np.array([x,0.,0.])-b)[...,None])[...,0]
            t=-a[:,2]/np.where(abs(dz)<1e-6,1.e-6,dz)
            bottom=a+axial*t[:,None]
            depth=TOP[j]-t
            d=np.clip(depth,0.,10./np.maximum(dz,1.e-5))
            endpoint=bottom+axial*d[:,None]
            off=norm(bottom[:,:2]);worst=np.maximum(off,norm(endpoint[:,:2]))
            within=(depth>=0)&(dz>.60)&(worst<=clearance+.25)&(t>=5)
            if j!=k:
                wrong.append(within)
                continue
            angle=tilt(piece)
            # Axial support-plane gap under the piece center. Plate upper face z=16.
            if i<=5:gap=b[:,2]-16
            else:
                starter=rel[:,i-5]
                up=starter[:,:,2]
                gap=np.sum((b-pos[:,i-5])*up,axis=1)-10.
            seated=within&(depth>=9)&(abs(gap)<=1)&(angle<=5.)
            m.update(peg_axis_depth_mm=depth,center_error_mm=norm(b[:,:2]-[x,0]),bottom_offset_mm=off,engaged_worst_offset_mm=worst,
                     radial_margin_mm=clearance-worst,relative_tilt_deg=angle,relative_twist_deg=np.rad2deg(np.unwrap(np.deg2rad(yaw(piece)))),
                     seat_gap_mm=gap,inserted=within.astype(int),seated=seated.astype(int))
        m['wrong_peg']=np.any(wrong,axis=0).astype(int)
    return out
def align(poses):
    E=load(J/'camera.json');s=load(J/'station.json');a=np.asarray(E['R'])
    def uv(p):
        q=a@(p-E['eye_mm']);x,y=q[:2]/q[2]
        k1,k2,p1,p2,k3=s['topdown_distortion'];r=x*x+y*y
        d=1.+k1*r+k2*r*r+k3*r*r*r
        return (np.asarray(s['topdown_K'])@np.r_[x*d+2*p1*x*y+p2*(r+2*x*x),y*d+p1*(r+2*y*y)+2*p2*x*y,1])[:2]
    rows=[]
    for f,px,py,rx,ry,z in load(META/'anchors.json'):
        if f>=len(poses):continue
        p=poses[f,0];r=rotation(p)
        pts=[p[:3]*1000+r@[SPOTS[i],0,h] for i,h in [(4,26),(0,z)]]
        uv_sim=np.array(list(map(uv,pts)));uv_true=np.array([[px,py],[rx,ry]])
        rows.append(dict(frame=f,uv_top_purple_red=uv_true,sim_uv=uv_sim,errors_px=norm(uv_sim-uv_true),board_xyz_mm=p[:3]*1000,board_yaw_deg=yaw(r)))
    return rows
def quickstats(folder):
    x=np.load(folder/'substeps.npz');p=x['pose'];imp=x['imp'];h=8
    z=metrics(p);frames=len(p[::h])
    out={}
    for i in range(10):
        a=z[i];ids=a['lowest_mm'];m=dict(max_low_mm=np.max(ids),peak_f=int(np.argmax(ids))/h,final_xyz_mm=p[-1,i,:3]*1e3,
           arm_frames=[before_runs(imp[:,i,j]>1e-7) for j in range(10,14)])
        if i:
            intervals=before_runs(a['seated'])
            m.update(first_insert=first(a['inserted']),first_seat=first(a['seated']),ever_wrong=first(a['wrong_peg']),end_seated=bool(a['seated'][-1]),last_seat_start=intervals[-1][0]/h if intervals and intervals[-1][1]==len(p)-1 else None)
        out[NAMES[i]]=m
    out['anchors']=align(p[::h])
    dump(folder/'diagnostics.json',out)
    print('max clear',np.round([v['lowest_mm'].max()for v in z.values()],2))
    for i in range(1,10):
        a=z[i]
        print(NAMES[i],first(a['inserted']),first(a['seated']),'end',a['seated'][-1],'gap',round(float(a['seat_gap_mm'][-1]),2),'off',round(float(a['engaged_worst_offset_mm'][-1]),2),'tilt',round(float(a['relative_tilt_deg'][-1]),2))
    for row in out['anchors']:print(row['frame'],row['errors_px'].round(2),row['board_xyz_mm'].round(1),round(row['board_yaw_deg'],1))
if __name__=='__main__':quickstats(D/sys.argv[1])
