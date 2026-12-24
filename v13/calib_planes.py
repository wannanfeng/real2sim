"""Independent F0 support registration, in mm.

The overhead desk width sets the height gauge. A horizontal plane supplies
two tilt coordinates and one normal displacement for each wrist. In-plane
motion and twist are unobservable and stay locked to the measured FK. Use
disjoint spatial blocks for fitting and testing. Adjacent depth pixels do
not count as independent experiments.
"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from experiments.io import digest, plain
from v12 import pose
from v12.pose_sources import Camera, first_image, image_digest, sources, support

WRISTS = ("wrist_left","wrist_right")
MAX_TILT_DEG = 5.
MAX_OFFSET_MM = 35.
EDGE_LIMIT_PX = 2.5
HOLDOUT_LIMIT_MM = 5.
METHOD = "F0 desk edge scale and robust wrist plane registration v1"


@lru_cache(maxsize=24)
def receipt(task, ep):
    cams, marks, hashes, _, missing = sources(task, ep)
    if missing or len(hashes)!=5:
        raise ValueError("The required F0 views are incomplete")
    model = {k:[v.k, v.d, v.r, v.t] for k,v in cams.items()}
    return digest(plain(dict(task=task,episode=ep,frames=hashes,observations=marks,cameras=model)))


def _image(task,ep,signal):
    image=first_image(task,ep,signal)
    if image_digest(image)!=sources(task,ep)[2].get(signal):
        raise ValueError("The F0 source fingerprint changed")
    return image


def desk(cam, rgb, height_bound):
    """Opposite edge profiles distinguish width from lateral misregistration.

    Worktop corner coordinates come from the registered 1194 x 610 mm desk
    model centered at X=600. Avoid rounded corners, the arms and the near edge.
    The nuisance common horizontal image shift is retained for diagnostics
    only. It cannot distinguish a displaced table from an overhead camera bias.
    """
    rows=[]
    gray=rgb.astype(float).mean(-1)
    for side in (-1,1):
        y=np.linspace(.2,.8,60)*610
        p=np.c_[np.full(len(y),600+side*597),y,np.zeros(len(y))]
        uv=cam.project(p)
        tangent=uv[-1]-uv[0]
        normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
        if normal[0]*side<0: normal*=-1
        steps=np.arange(-12,13)
        points=uv[:,None]+steps[None,:,None]*normal
        luma=map_coordinates(gray,np.moveaxis(points[:,:,::-1],-1,0),order=1,mode="nearest")
        edge=luma[:,:-1]-luma[:,1:]
        j=np.argmax(edge,axis=1)
        ix=np.arange(len(j))
        valid=(edge[ix,j]>8)&(j>0)&(j<len(steps)-2)
        j=np.clip(j,1,len(steps)-3)
        left,value,right=edge[ix,j-1],edge[ix,j],edge[ix,j+1]
        shift=steps[j]+.5+np.clip(.5*(right-left)/np.maximum(2*value-right-left,1.),-.5,.5)
        block=ix//5
        rows.append((p[valid],uv[valid],normal,shift[valid],block[valid]))
    train=[b%2==0 for *_,b in rows]
    if any(min(m.sum(),(~m).sum())<12 for m in train):
        raise ValueError("Insufficient opposite-edge image coverage")

    def errors(x):
        # Exact reprojection includes Brown distortion and perspective.
        return [(cam.project(p+[0.,0.,x[0]])-uv)@normal+normal[0]*x[1]-offset
                for p,uv,normal,offset,_ in rows]

    def residual(x):
        return np.concatenate([e[m] for e,m in zip(errors(x),train,strict=True)])

    sol=least_squares(residual,[0.,0.],loss="soft_l1",f_scale=.8,
                       bounds=([-height_bound,-12.],[height_bound,12.]))
    if not sol.success or np.linalg.matrix_rank(sol.jac)<2 or np.any(sol.active_mask):
        raise ValueError("Desk height not resolved within the registration envelope")
    holdout=[np.abs(e[~m]) for e,m in zip(errors(sol.x),train,strict=True)]
    loss=[float(np.median(e)) for e in holdout]
    if max(loss)>EDGE_LIMIT_PX: raise ValueError("Independent desk edges disagree")
    return dict(height_mm=float(sol.x[0]),nuisance_px=float(sol.x[1]),
                train_count=int(len(sol.fun)),holdout_counts=[len(e) for e in holdout],
                held_out_median_px=loss,held_out_limit_px=EDGE_LIMIT_PX,
                source="F0 overhead side edges. Even 5-profile blocks fit, odd blocks held out.")


def clouds(cam,depth):
    v,u=np.mgrid[32:311:3,32:607:3]
    keep=(v<256)|((u>200)&(u<428))
    v,u=v[keep],u[keep]
    d=depth[v,u]
    xyz=cam.eye+cam.rays(np.c_[u,v])*d[:,None]
    keep=(d>0)&((xyz[:,:2]>[35,35])&(xyz[:,:2]<[1165,575])).all(1)&(abs(xyz[:,2])<45.)
    # A checkerboard of 48 x 48 pixel blocks. Use exactly the same area
    # selection in both halves. Keep the original coordinates of all samples.
    ix=(u//48+v//48)%2
    return [xyz[keep&(ix==k)] for k in (0,1)]


def plane(cam,xyz,height):
    """Fit z = slope * (xy - eye.xy) + h. Rotate around the measured eye."""
    if len(xyz)<400:raise ValueError("Insufficient surface samples")
    A=np.c_[xyz[:,:2]-cam.eye[:2],np.ones(len(xyz))]
    if np.linalg.matrix_rank(A)<3:raise ValueError("Degenerate support plane")
    fit=least_squares(lambda x:A@x-xyz[:,2],[0.,0.,np.median(xyz[:,2])],loss="soft_l1",f_scale=2.)
    for _ in range(3):
        use=np.abs(A@fit.x-xyz[:,2])<6.
        if (use.sum()<200 or use.mean()<.45 or
              np.linalg.svd(A[use,:2]-A[use,:2].mean(0),compute_uv=False)[-1]<20*np.sqrt(use.sum())):
            raise ValueError("Wrist plane lacks spatial support")
        fit=least_squares(lambda x:A[use]@x-xyz[use,2],fit.x,loss="soft_l1",f_scale=2.)
    if not fit.success:raise ValueError("Plane optimizer failed")
    norm=np.r_[-fit.x[:2],1.]
    axis=np.cross(norm,[0.,0.,1.])
    length=np.linalg.norm(axis)
    rotation=Rotation.from_rotvec(axis*(np.arctan(length)/length if length>0 else 1.))
    level=cam.eye[2]+(fit.x[2]-cam.eye[2])/np.linalg.norm(norm)
    # Express both changes in the camera frame so a frozen mount transfers
    # when the next demonstration starts at a different FK orientation.
    Q=cam.r@rotation.as_matrix().T@cam.r.T
    return dict(rotation_rad=Rotation.from_matrix(Q).as_rotvec(),
                translation_mm=cam.r@[0.,0.,height-level],
                train_count=len(xyz),inlier_count=int(use.sum()),
                estimated_level_mm=float(level),train_median_mm=float(np.median(np.abs(fit.fun))))


def corrected(cam,change):
    rot=np.asarray(change["rotation_rad"],float)
    tr=np.asarray(change["translation_mm"],float)
    if rot.shape!=(3,) or tr.shape!=(3,) or not np.isfinite([rot,tr]).all():
        raise ValueError("Invalid hand-eye correction")
    if np.rad2deg(np.linalg.norm(rot))>MAX_TILT_DEG or np.linalg.norm(tr)>MAX_OFFSET_MM:
        raise ValueError("Effective correction outside engineering bounds")
    new_r=Rotation.from_rotvec(rot).as_matrix()@cam.r
    return Camera(cam.k,cam.d,new_r,-new_r@(cam.eye+cam.r.T@tr))


def check_depth(cam,alt,xyz,height):
    if len(xyz)<200:raise ValueError("Insufficient held-out depth")
    xyz_new=alt.eye+(xyz-cam.eye)@cam.r.T@alt.r
    raw,refined=np.abs(xyz[:,2]-height),np.abs(xyz_new[:,2]-height)
    if (np.median(refined)>HOLDOUT_LIMIT_MM or np.median(refined)>np.median(raw)+.25
             or (refined<=6.).mean()<.45):
        raise ValueError("No reliable support on held-out wrist blocks")
    return dict(held_out_count=len(xyz),raw_median_mm=float(np.median(raw)),
                corrected_median_mm=float(np.median(refined)),held_out_limit_mm=HOLDOUT_LIMIT_MM,
                corrected_inliers=int((refined<=6.).sum()))


def observations(task,ep,change=None):
    """Estimate from training depth only. A supplied correction is never refit."""
    from v11.environment import LIMITS
    cams=dict(sources(task,ep)[0])
    gauge=desk(cams["overhead"],_image(task,ep,"topdown_left"),LIMITS[task][1])
    z=gauge["height_mm"]
    diagnostics={}
    result={}
    checks={}
    planes={}
    for name in WRISTS:
        cam=cams[name]
        depth=_image(task,ep,name+"_depth")
        train,test=clouds(cam,depth)
        if change is None:
            estimate=plane(cam,train,z)
            result[name]={key:estimate.pop(key) for key in ("rotation_rad","translation_mm")}
            diagnostics[name]=estimate
        else:
            result[name]=change[name]
        alt=corrected(cam,result[name])
        checks[name]=check_depth(cam,alt,test,z)
        planes[name]=support(alt,depth)
        cams[name]=alt
    if pose._plane(planes,z)["status"]!="pass":raise ValueError("New cameras disagree on support")
    return cams,planes,plain(dict(desk=gauge,transforms=result,training=diagnostics,validation=checks))
