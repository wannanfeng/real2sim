"""Reconstruct the hollow shell from the signed SDK triangle soup in mm."""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from v12.asset_sources import _yam, ROOT

def clip(t,plane,d):
    """Intersect triangles with a half-space. Keep vertices on the source skin."""
    s=t@np.asarray(plane)-d
    keep=s>=-1e-9
    pieces=[t[keep.all(1)]]
    for n in (1,2):
        select=keep.sum(1)==n
        if not select.any():continue
        j=(keep[select] if n==1 else ~keep[select]).argmax(1)
        ids=(np.arange(len(j))[:,None],(j[:,None]+np.arange(3))%3)
        a,b,c=t[select][ids].transpose(1,0,2)
        u,v,w=s[select][ids].T
        q=a+(b-a)*(u/(u-v))[:,None]
        r=a+(c-a)*(u/(u-w))[:,None]
        if n==1:pieces.append(np.stack([a,q,r],1))
        else:pieces.extend((np.stack([q,b,c],1),np.stack([c,r,q],1)))
    return np.vstack(pieces)

def reduce(t,tol):
    """Inscribed approximation by furthest uncovered source vertices."""
    p=np.unique(t.reshape(-1,3).round(7),axis=0)
    ids=list(np.unique(np.r_[p.argmin(0),p.argmax(0)]))
    if np.linalg.matrix_rank(p[ids]-p[ids[0]])<3:
        ids=list(np.unique(np.append(ids,ConvexHull(p).vertices)))
    while True:
        eq=ConvexHull(p[ids]).equations
        d=(p@eq[:,:3].T+eq[:,3]).max(1)
        if d.max()<=tol:break
        ids.append(int(d.argmax()))
    x=p[ids]
    x=x[ConvexHull(x).vertices]
    # Avoid submitting nearly coplanar vertices, which the cooker may drop.
    while len(x)>4:
        costs=[]
        for j in range(len(x)):
            q=np.delete(x,j,axis=0)
            if np.linalg.matrix_rank(q-q[0])<3:continue
            eq=ConvexHull(q).equations
            loss=(eq[:,:3]@x[j]+eq[:,3]).max()
            if loss<.79:
                costs.append(((p@eq[:,:3].T+eq[:,3]).max(),j))
        if not costs:break
        x=np.delete(x,min(costs)[1],axis=0)
    return x

@lru_cache(maxsize=16)
def button(i,n=12,tol=.52):
    from scripts.real2sim.common import mesh
    v,t,_=mesh(i)
    tri=v[t].astype(float)
    # Flat bottom and open skirt for the base. Dome and lip for the cap.
    cuts=[(0,2.2,6),(2.2001,15,n),(15,26,n)] if i<3 else [(24,31,n),(31,35,n),(35,38,n),(38,41,8)]
    parts=[]
    for a,b,count in cuts:
        sector=clip(clip(tri,[0,0,1],a),[0,0,-1],-b)
        for j in range(count):
            lo,hi=np.arange(j,j+2)*(2*np.pi/count)
            sub=sector
            if count>1:
                sub=clip(sub,[-np.sin(lo),np.cos(lo),0],0)
                sub=clip(sub,[np.sin(hi),-np.cos(hi),0],0)
            parts.append(reduce(sub,tol))
    return parts

@lru_cache(maxsize=1)
def fingers():
    parts=[]
    for name,tri,_ in _yam(ROOT):
        v,t=np.unique((tri*.001).reshape(-1,3).astype('f4'),axis=0,return_inverse=True)
        parts.append((v,t.reshape(-1,3).astype('i4')))
    return parts

from contextlib import contextmanager
from unittest.mock import patch

@lru_cache(maxsize=6)
def parts(i):
    result=[]
    for part in button(i):
        v=np.ascontiguousarray(part*.001,dtype='f4')
        t=np.ascontiguousarray(ConvexHull(v).simplices.reshape(-1),dtype='i4')
        result.append((v,t))
    return result

@contextmanager
def apply(engine):
    """Keep dynamic bodies and joints. Replace only their shape submissions."""
    from pxr import UsdPhysics as P,UsdGeom as G,PhysxSchema as X
    old=engine.Core.hull
    def hull(lane,v,t):
        if not lane.name.startswith('D'):return old(lane,v,t)
        i=int(lane.name[1:])
        if i<6:
            for verts,tri in parts(i):
                old(lane,verts,tri)
                p=lane.st.GetPrimAtPath(lane.path+'/hull%d'%(lane.cnt-1))
                X.PhysxConvexHullCollisionAPI.Apply(p).CreateHullVertexLimitAttr(255)
        elif 6<=i<10:
            done=lane.__dict__.setdefault('_submitted_fingers',set())
            if i in done:return
            done.add(i)
            pts,faces=fingers()[i-6]
            author_mass(lane.st.GetPrimAtPath(lane.path),i-6)
            old(lane,pts,faces.ravel())
            p=lane.st.GetPrimAtPath(lane.path+'/hull%d'%(lane.cnt-1))
            P.MeshCollisionAPI(p).GetApproximationAttr().Set('none')
            G.Mesh(p).CreateDoubleSidedAttr(True)
        else:raise ValueError("Unexpected mesh owner")
    batch=engine.Batch
    initialize=batch.__init__
    def init(b,*a,**kw):
        initialize(b,*a,**kw)
        # The triangle-mesh importer supplies a 1 kg fallback even when the USD
        # specifies the kinematic mass. Restore only those four inactive masses.
        idx=np.ascontiguousarray(b.order.reshape(b.n,-1)[:,6:10].ravel(),dtype='uint32')
        masses=b.body.get_masses().copy()
        before=masses.copy()
        masses[idx]=.034
        b.body.set_masses(masses,idx)
        check=b.body.get_masses()
        if not np.allclose(check,masses,atol=1e-7,rtol=0):
            b.close()
            raise ValueError("Kinematic mass import could not be verified")
        b.pad_mass_import=(before[idx].ravel().tolist(),check[idx].ravel().tolist())
    with patch.object(engine.Core,'hull',hull),patch.object(batch,'__init__',init):
        yield

@lru_cache(maxsize=4)
def inertia(k):
    """Integrate the signed, closed finger volume. Preserve the registered mass."""
    from scipy.spatial.transform import Rotation
    v,t=fingers()[k]
    a=v[t].astype(float)
    weight=np.linalg.det(a)
    weight/=weight.sum()
    tot=a.sum(1)
    centroid=weight@tot/4.
    second=(np.einsum('i,ij,ik->jk',weight,tot,tot)+np.einsum('i,iaj,iak->jk',weight,a,a))/20.
    cov=second-np.outer(centroid,centroid)
    eig,frame=np.linalg.eigh(.034*(np.trace(cov)*np.eye(3)-cov))
    if min(eig)<=0:raise ValueError("Nonpositive finger inertia")
    if np.linalg.det(frame)<0:frame[:,2]*=-1
    return centroid,eig,Rotation.from_matrix(frame).as_quat()

def author_mass(p,k):
    from pxr import Gf,UsdPhysics as P
    a=P.MassAPI(p)
    c,d,q=inertia(k)
    a.CreateCenterOfMassAttr(Gf.Vec3f(*c.tolist()))
    a.CreateDiagonalInertiaAttr(Gf.Vec3f(*d.tolist()))
    a.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3].tolist())))
