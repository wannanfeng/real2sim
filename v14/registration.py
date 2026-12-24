"""Independent F0 registration against the back edge of the common worktop."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from experiments.io import plain
from v12.pose_sources import Camera
from v13 import calib_planes as planes

base_observations=planes.observations

def align(cam,raw,frame,z):
    # Only the table-normal rotation was identifiable from the depth plane.
    # Resolve the table's fore-aft axis using an independent image landmark.
    # The 1.2 m wide tabletop extends 610 mm from the robot-side edge.
    x=np.arange(75,570,5)
    xx=np.linspace(30.,1170.,301)
    edge=np.column_stack([xx,np.full_like(xx,610.),np.full_like(xx,z)])
    def project(y):
        pts=edge.copy()
        pts[:,1]-=y
        pix=cam.project(pts)
        ok=(pix[:,0]>-50)&(pix[:,0]<690)
        uv=pix[ok]
        if len(uv)<20 or (np.diff(uv[:,0])<=0).any():raise ValueError("Ambiguous edge")
        return np.interp(x,*uv.T,left=np.nan,right=np.nan)
    u=project(0.)
    grad=gaussian_filter1d(frame.astype(float).mean(2),1.,order=1,axis=0)
    obs=np.full(len(u),np.nan)
    for k,(col,center) in enumerate(zip(x,u)):
        if not 30<center<260:continue
        lo=int(round(center))-20
        f=grad[lo:lo+41,col-2:col+3].mean(1)
        j=int(f.argmax())
        if 0<j<40 and f[j]>4:
            obs[k]=lo+j+.5*(f[j+1]-f[j-1])/max(2*f[j]-f[j+1]-f[j-1],1e-6)
    train=np.isfinite(obs)&((np.arange(len(x))//5)%2==0)
    test=np.isfinite(obs)&~train
    if min(train.sum(),test.sum())<20:raise ValueError("Insufficient edge evidence")
    dz=cam.eye-raw.eye
    radius=np.sqrt(max(0.,planes.MAX_OFFSET_MM**2-dz[0]**2-dz[2]**2))
    if radius<1:raise ValueError("No admissible offset")
    # 3 px of correlated edge uncertainty, 15 mm prior on the unobserved translation.
    def loss(value):
        err=project(value[0])[train]-obs[train]
        return np.r_[np.nan_to_num(err,nan=40.)/(3.*np.sqrt(train.sum())),value[0]/15.]
    y=float(least_squares(loss,[0.],bounds=(-radius-dz[1]+.01,radius-dz[1]-.01),
        loss='soft_l1',f_scale=.45).x[0])
    corrected=project(y)
    before,after=[np.median(abs(p[test]-obs[test])) for p in [u,corrected]]
    if not np.isfinite(after) or after>=before or after>planes.EDGE_LIMIT_PX:
        raise ValueError("Unconfirmed fore-aft shift")
    return y,dict(source="F0 wrist rear desk edge, 25 px alternating image strips",
        training=int(train.sum()),validation=int(test.sum()),before_px=before,after_px=after,
        eye_y_mm=y,limit_px=planes.EDGE_LIMIT_PX)

def observations(task,ep,change=None):
    cams,levels,report=base_observations(task,ep,change)
    if change is not None:return cams,levels,report
    original=planes.sources(task,ep)[0]
    z=report['desk']['height_mm']
    report['edge_check']={}
    for key in planes.WRISTS:
        try:
            y,receipt=align(cams[key],original[key],planes._image(task,ep,key+'_left'),z)
            trial=dict(report["transforms"][key])
            trial["translation_mm"]=(trial["translation_mm"]+original[key].r@np.array([0.,y,0.])).tolist()
            new=planes.corrected(original[key],trial)
            depth=planes._image(task,ep,key+'_depth')
            check=planes.check_depth(original[key],new,planes.clouds(original[key],depth)[1],z)
            level=planes.support(new,depth)
            if abs(new.eye[2]-cams[key].eye[2])>.001:raise ValueError("Changed table-normal registration")
            levels[key]=level;cams[key]=new
            report['transforms'][key]=trial
            report['validation'][key]=check
            report['edge_check'][key]=dict(status='applied',**receipt)
        except ValueError as exc:
            report['edge_check'][key]=dict(status='unchanged',reason=str(exc))
    return cams,levels,plain(report)
