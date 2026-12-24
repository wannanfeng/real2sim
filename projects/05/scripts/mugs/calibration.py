"""Fit the worktop edges under the station prior, check independent LED residuals. Adapted from fit21/calib21.py."""
from reg import *
from functools import lru_cache
K,dist=viewing('topdown')
@lru_cache(None)
def sample(i):return array('topdown_left'),np.load(D/'obs.npz')['q']
def R(v):return Rot.from_rotvec(v).as_matrix()
def yaw(x):return Rot.from_euler('z',x).as_matrix()
v=np.array([2.630714559315534, -0.004422304989511541, -0.008213168959251624, -246.34903771785014, 465.77483484610224, 808.6613845163365, 509.3197732535054, -3.583042105151902e-05, -0.01780587395941608, -12.476537942768692, 39.30525973823065, 39.17343090370229, -0.6366855160367327])
def detectors(k):
    im,q=sample(k)
    signals=[]
    for n,rgb in enumerate(im):
        # A green LED produces a local patch of high green-red and green-blue contrast.
        r,g,b=cv.split(rgb[80:])
        mask=cv.bitwise_and(cv.inRange(cv.subtract(g,r),30,255),cv.inRange(cv.subtract(g,b),5,255))
        mask=cv.bitwise_and(mask,cv.inRange(g,100,255))
        if not cv.countNonZero(mask):continue
        count,lab,stats,cent=cv.connectedComponentsWithStats(mask)
        for j in range(1,count):
            x,y,w,h,area=stats[j]
            if 1<=area<160 and w<30 and h<30:
                xmax=g[y:y+h,x:x+w].max()
                if xmax>=133: signals.append([k,n,*[cent[j,0],cent[j,1]+80],area,xmax])
    return np.asarray(signals)
def edge_data(i):
    im=sample(i)[0]
    a=np.median(np.stack([cv.cvtColor(im[n],cv.COLOR_RGB2GRAY) for n in np.linspace(0,len(im)-1,15).astype(int)]),axis=0)
    y=np.arange(168,325,2);x=np.arange(128,517,2);x0=np.arange(156,476,2)
    parts=[]
    for edge,axis,along,centre,sgn,width in [
        (0,0,y,136-.30*(y-170),1,15),
        (1,0,y,497+.30*(y-170),-1,15),
        (2,1,x,346-.014*(x-320),-1,14),
        (3,1,x0,149-.008*(x0-320),1,10)]:
        cross=np.clip(centre.round().astype(int)[:,None]+np.arange(-width,width+1),0,a.shape[1-axis]-1)
        f=a[along[:,None],cross] if axis==0 else a[cross,along[:,None]]
        dif=sgn*np.diff(f,axis=1)
        j=np.argmax(dif,axis=1)
        idx=np.arange(len(j))
        v=dif[idx,j]
        j=np.clip(j,1,len(dif[0])-2)
        denom=2*v-dif[idx,j-1]-dif[idx,j+1]
        t=(dif[idx,j+1]-dif[idx,j-1])*.5/np.maximum(denom,1)
        pos=cross[idx,j]+.5+np.clip(t,-.5,.5)
        uv=np.c_[pos,along] if axis==0 else np.c_[along,pos]
        parts.append(np.c_[np.full(len(idx),edge),uv,v][v>9])
    p=np.vstack(parts)
    rays=np.c_[cv.undistortPoints(p[:,None,1:3].copy(),K,dist).reshape(-1,2),np.ones(len(p))]
    return p,rays
def table_res(v,b,edge):
    p,rays=edge
    ray=rays@R(v[:3])
    eye=-R(v[:3]).T@v[3:6]
    # table centre-of-front-edge in the robot frame, plus heading.
    h=b[3] if len(b)==4 else 0
    pt=eye+ray*((h-eye[2])/ray[:,2])[:,None]
    tab=(pt-[b[0],b[1],h])@yaw(b[2])
    code=p[:,0].astype(int)
    return tab[np.arange(len(pt)),(code>=2).astype(int)]-np.array([-597,597,0,610])[code]
def register_table(v,edge,free_z=False):
    b=[255,50,.01]
    if free_z:b.append(0)
    for scale in [10.,3.]:
        b=least_squares(lambda a:table_res(v,a,edge),b,loss='cauchy',f_scale=scale).x
    return b
def table_frame(v,b):
    h=b[3] if len(b)==4 else 0.
    base=(np.array([[0,0,0],[v[6],0,0]])-[b[0],b[1],h])@yaw(b[2])+[600,0,0]
    rotation=R(v[:3])@yaw(b[2])
    eye=(-R(v[:3]).T@v[3:6]-[b[0],b[1],h])@yaw(b[2])+[600,0,0]
    return dict(base_mm=base,offset_mm=base-1000*np.asarray(BASES),yaw_deg=np.degrees(v[7:9]-b[2]),eye_mm=eye,
                world_to_camera_R=rotation,world_to_camera_t_mm=-rotation@eye)

def solve():
    edge=edge_data(99)
    b=register_table(v,edge,True)
    diag=table_frame(v,b)
    sta['desk_cameras']['F']=diag
    print('table fit mm',b,'mad',np.median(np.abs(table_res(v,b,edge))))
    print(diag)
    x=rackfit(first);rackfit(placed)
    print('objects',world([[197.1,212.5],[392.4,242.2],[402,190],[434.2,126.6],[307,227],[303.5,177]],np.array([95,95,10,320,10,320]),'F'))
    led=detectors(99);led=led[(led[:,4]>=3)&(led[:,3]<357)]
    q=sample(99)[1];q=q+np.gradient(q,axis=0)*v[12]
    import arm21
    arm21.YAW21[:]=v[7:9]-b[2]
    F=robot(q,diag['base_mm']/1000)[0]
    pp=np.stack([F[side+'_link3']for side in ['left','right']],1)
    px=project(1000*pp[:,:,:3,3]+pp[:,:,:3,:3]@v[9:12],'F').reshape(len(q),2,2)
    dist=px[led[:,1].astype(int)]-led[:,None,2:4]
    err=np.linalg.norm(dist,axis=2)
    checks=[]
    for side in range(2):
        pick=(np.min(err,axis=1)<23)&(np.argmin(err,axis=1)==side)
        vals=np.percentile(err[pick,side],[50,90,95,99])
        print('LED',side,pick.sum(),vals,np.median(dist[pick,side],0));checks.append([int(pick.sum()),*vals])
    diag.update(edge_mad_mm=np.median(np.abs(table_res(v,b,edge))),led_n_p50_p90_p95_p99_px=checks,desk=b,station_priors=v)
    return diag
if __name__=='__main__':
    data=solve()
    (D/'registration.json').write_text(json.dumps(data,default=lambda x:x.tolist(),indent=2))
