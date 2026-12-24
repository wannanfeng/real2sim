"""Independent YAM station kinematics and shell extraction (SI)."""
import json
from pathlib import Path
from functools import lru_cache
from model16 import *
from yam import robot as _vendor
YAW21=np.deg2rad(json.loads((Path(__file__).resolve().parents[2]/"data/registration.json").read_text())["yaw_deg"])
def robot(q,bases):
    fr,files,tips=_vendor(q,bases)
    for j,side in enumerate(('left','right')):
        R=basis(YAW21[j]);b=np.asarray(bases[j])
        x=xf(b-R@b,R)
        for key in fr:
            if key.startswith(side+'_'):fr[key]=x@fr[key]
        tips[side]=x@tips[side]
    return fr,files,tips
from geometry19 import finger_mesh,hull
# Preserve driver slots for the two cameras and palms. Four pad goals + 16 real shell frames.
ORDER=tuple(s+'_'+k for s in ('left','right') for k in ('link1','link2','link3','gripper','camera'))+tuple(s+'_'+k for s in ('left','right') for k in ('base','link4','link5'))
DRIVERS=4+len(ORDER)
def forward(q,reg):
    frames,_,tips=robot(q,np.array(BASES)+np.array(reg))
    targets=[]
    for j,side in enumerate(('left','right')):
        tcp=tips[side]
        for sign in (-1.,1.):
            mat=tcp.copy()
            mat[:,:3,3]+=(q[:,j*7+6,None]*TRAVEL+.0027)*sign*tcp[:,:3,0]-tcp[:,:3,2]*.013
            targets.append(mat)
    return np.stack([tips['left'],tips['right']],1),np.stack(targets+[frames[k] for k in ORDER],axis=1)
def path(q0,commands,params):
    q=drive(q0,commands,params)
    subs=q[:-1,None]+np.diff(q,axis=0)[:,None]*np.linspace(0,1,SUB+1)[None,1:,None]
    tips,frames=forward(np.r_[q[:1],subs.reshape(-1,14)],params['offset'])
    return q,tips[::SUB],encode(frames)

@lru_cache(None)
def shells21():
    _,files,_=robot(np.zeros((1,14)),BASES)
    meshes={}
    for name in ORDER:
        a=np.fromfile(files[name],offset=84,dtype=[('n','<f4',3),('v','<f4',(3,3)),('f','<u2')])
        v,t=np.unique(a['v'].reshape(-1,3),axis=0,return_inverse=True)
        idx=t.reshape(-1,3);x,y,z=v[idx].transpose(1,0,2)
        ok=np.linalg.norm(np.cross(y-x,z-x),axis=1)>1.e-13
        meshes[name]=(v,idx[ok].ravel().astype('i4'))
    return meshes

def clip(v,axis,cut,sign):
    # Clip triangles to a half-space. Intersections keep the true section at the cut.
    keep=sign*(v[:,:,axis]-cut)>=0
    z=v[keep.all(1)]
    tris=[]
    for a,mask in zip(v[keep.any(1)&~keep.all(1)],keep[keep.any(1)&~keep.all(1)]):
        p=[]
        for k in range(3):
            if mask[k]!=mask[k-1]:
                p.append(a[k-1]+(a[k]-a[k-1])*((cut-a[k-1,axis])/(a[k,axis]-a[k-1,axis])))
            if mask[k]:p.append(a[k])
        for k in range(1,len(p)-1):tris.append([p[0],p[k],p[k+1]])
    return np.concatenate([z,np.array(tris).reshape(-1,3,3)])

@lru_cache(None)
def fingers21():
    out=[]
    for v in finger_mesh():
        pieces=[]
        # Tip, outside face, back, knuckle and mounting rack. The crossing racks
        # are hardware, not a solid block between the two fingers.
        for a,b in zip([-.0002,.0175,.033,.047,.060,.070,.080],[.0175,.033,.047,.060,.070,.080,.096]):
            tri=clip(clip(v,2,.013-a,-1),2,.013-b,1)
            if len(tri):
                axis=1 if .0175<=a<.06 else 0 if a==.070 else None
                if axis is None:pieces.append(hull(tri.reshape(-1,3)))
                else:pieces.extend(hull(clip(tri,axis,0.,sgn).reshape(-1,3)) for sgn in (-1,1))
        out.append(pieces)
    return out
