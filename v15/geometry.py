"""Source-only partitions. All reconstruction happens before reset, in millimetres."""
from functools import lru_cache
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from scipy.spatial import ConvexHull
from v14 import geometry as source
from v12 import asset_geometry as geo
from v11 import strict

def simplify(points,tol=.65):
    # A compact inscribed polytope supported entirely on the clipped geometry.
    p=np.unique(points.reshape(-1,3).round(6),axis=0)
    if len(p)<4 or np.linalg.matrix_rank(p-p[0],tol=.0001)<3:return None
    p=p[ConvexHull(p).vertices]
    if len(p)<=6:return p
    ids=list(np.unique(np.r_[p.argmin(0),p.argmax(0)]))
    if np.linalg.matrix_rank(p[ids]-p[ids[0]])<3:
        _,_,v=np.linalg.svd(p-p.mean(0),full_matrices=False)
        f=p@v.T
        ids=list(np.unique(np.r_[ids,f.argmin(0),f.argmax(0)]))
    if np.linalg.matrix_rank(p[ids]-p[ids[0]])<3:return p
    while len(ids)<min(len(p),160):
        eq=ConvexHull(p[ids]).equations
        d=(p@eq[:,:3].T+eq[:,3]).max(1)
        if d.max()<=tol:break
        ids.append(int(d.argmax()))
    q=p[ids]
    q=q[ConvexHull(q).vertices]
    # Eliminate almost coplanar vertices only inside a bounded shape error.
    for step in range(24):
        if len(q)<=4:break
        h=ConvexHull(q)
        candidates=[]
        for j in range(len(q)):
            # Only the one-ring can form a new supporting face.
            near=np.unique(h.simplices[(h.simplices==j).any(1)])
            ring=q[near[near!=j]]
            if len(ring)>3 and np.linalg.matrix_rank(ring-ring[0])==3:
                eq=ConvexHull(ring).equations
                cost=(q[j]@eq[:,:3].T+eq[:,3]).max()
            else:
                n=np.cross(ring[1]-ring[0],ring[2]-ring[0])
                cost=abs((q[j]-ring[0])@n)/max(1e-10,np.linalg.norm(n))
            if cost<.8:candidates.append((cost,j))
        changed=False
        for _,j in sorted(candidates):
            a=np.delete(q,j,0)
            if np.linalg.matrix_rank(a-a[0])<3:continue
            eq=ConvexHull(a).equations
            if (p@eq[:,:3].T+eq[:,3]).max()<=max(1.,tol):
                q=a;changed=True;break
        if not changed:break
    return q

def poly(q):
    v=np.ascontiguousarray(q*.001,dtype='f4')
    h=ConvexHull(v)
    tri=h.simplices.copy()
    a,b,c=v[tri].transpose(1,0,2)
    flip=(np.cross(b-a,c-a)*h.equations[:,:3]).sum(1)<0
    tri[flip]=tri[flip,::-1]
    return v,tri.astype('i4').ravel()

def cells(tri,edges,solid=False):
    """Separate thin walls from the core without filling a hole across a seam."""
    for a,b,n in edges:
        band=source.clip(source.clip(tri,[0,0,1],a),[0,0,-1],-b)
        for k in range(n):
            x,y=np.arange(k,k+2)*(2*np.pi/n)
            patch=band
            if n>1:
                patch=source.clip(patch,[-np.sin(x),np.cos(x),0],0)
                patch=source.clip(patch,[np.sin(y),-np.cos(y),0],0)
            if len(patch):
                values=patch.reshape(-1,3)
                if solid:
                    # A thin surface sliver is a poor solid proxy. Include the
                    # center of the occupied section in each star-shaped piece.
                    center=values.mean(0)
                    center[:2]*=max(0.,1.-2.3/max(.001,np.linalg.norm(center[:2])))
                    values=np.vstack([values,center])
                q=simplify(values)
                if q is not None and ConvexHull(q).volume>.01:yield q

def inner_floor(tri):
    v=tri.reshape(-1,3)
    area=geo.bounds(v)
    z0,z1=area[:,2]
    near=(area[1,:2]-area[0,:2])*.015
    box=np.vstack([np.r_[-near,z0],np.r_[near,z1]])
    lo,hi=geo._raster(tri,2,box,7)
    if not np.isfinite(hi).all() or np.ptp(hi)>.8 or np.median(hi)>=z0+.35*(z1-z0):
        raise ValueError("No unambiguous open interior")
    return float(hi.max()+.03)

@lru_cache(maxsize=12)
def mug_parts(i):
    from common import mesh,collision_data
    if i==0:
        v,t,_,comp=mesh(i)
        disk=v[t[comp[t[:,0]]==0]]
        base=[('base' if k==0 else 'base_'+str(k),*poly(q)) for k,q in enumerate(cells(disk,[(-.5,14.,12)]))]
        return base+[(tag,*poly(simplify(pts.astype(float)*1000,.84))) for tag,pts,_ in collision_data(i) if tag!='base']
    p,t,_,component=mesh(i)
    cup=p[t[component[t[:,0]]==0]]
    z=inner_floor(cup)
    edges=[(-1,z,6),(z,12.,18),(12.,32.,24),(32.,96.,36)]
    result=[(('foot' if j==0 else 'foot_'+str(j)) if j<6 else 'wall_'+str(j-6),*poly(q)) for j,q in enumerate(cells(cup,edges))]
    for label,v,f in collision_data(i):
        if label.startswith('handle_'):result.append((label,*poly(simplify(v.astype(float)*1000,.55))))
    return result

@lru_cache(maxsize=24)
def solid_parts(i,sections=12,levels=4):
    from geometry39 import geo as shape
    v,t,_=shape(i)
    z=np.linspace(v[:,2].min()-.01,v[:,2].max()+.01,levels+1)
    result=[]
    for q in cells(v[t],[(a,b,sections) for a,b in zip(z,z[1:])],solid=True):
        result.append(poly(q))
    if not result:raise ValueError('Missing surface')
    return result

def fingers():
    return [[(v,t.ravel())] for v,t in source.fingers()]

def watch_parts(i):
    return solid_parts(i,4,2) if i<2 else solid_parts(i,16,6)

@contextmanager
def apply(task,engine,scale=0):
    """Common active finger and rigid surface adapter for every station."""
    from pxr import UsdGeom as G,UsdPhysics as P,PhysxSchema as X
    from contextlib import ExitStack
    first=strict.FINGERS[task]
    batch=engine.Batch
    initialize=batch.__init__
    shape=engine.Shape.__init__
    def populate(lane,*a,**kw):
        old=engine.Core
        class Submit:
            @staticmethod
            def hull(body,v,t):
                i=int(body.name[1:]) if body.name.startswith('D') else -1
                if task==17 and 0<=i<6:parts=source.parts(i)
                elif task==39 and 0<=i<5:parts=watch_parts(i)
                else:return old.hull(body,v,t)
                for points,tri in parts:
                    old.hull(body,points,tri)
                    p=body.st.GetPrimAtPath(body.path+'/hull%d'%(body.cnt-1))
                    X.PhysxConvexHullCollisionAPI.Apply(p).CreateHullVertexLimitAttr(255)
        if task==39:
            from experiments import case_parts as segments
            prior=segments.parts
            def sections(i):
                if i==5:return prior(i)
                return segments.partition(prior(i),6)
            with patch.object(engine,'Core',Submit),patch.object(segments,'parts',sections):shape(lane,*a,**kw)
        else:
            with patch.object(engine,'Core',Submit):shape(lane,*a,**kw)
        if task==39:adjust_components(lane)
        for j in range(4):
            parent=lane.st.GetPrimAtPath(lane.prefix+f'D{first+j:02d}')
            p,=[p for p in parent.GetChildren() if p.HasAPI(P.CollisionAPI)]
            if p.HasAPI(X.PhysxConvexHullCollisionAPI):p.RemoveAPI(X.PhysxConvexHullCollisionAPI)
            P.MeshCollisionAPI(p).GetApproximationAttr().Set('none')
            G.Mesh(p).CreateDoubleSidedAttr(True)
            source.author_mass(parent,j)
        compliant(lane,engine,first,scale[lane.i] if type(scale)==list else scale,a[-1])
    def init(b,*a,**kw):
        initialize(b,*a,**kw)
        idx=np.ascontiguousarray(b.order.reshape(b.n,-1)[:,first:first+4].ravel(),dtype='uint32')
        masses=b.body.get_masses().copy()
        before=masses.copy()
        masses[idx]=.034
        b.body.set_masses(masses,idx)
        check=b.body.get_masses()
        if not np.allclose(check,masses,atol=1e-7,rtol=0):
            b.close()
            raise ValueError('Mass import changed dynamic bodies')
        b.pad_mass_import=(before[idx].ravel().tolist(),check[idx].ravel().tolist())
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(engine,'fingers21',fingers))
        if task==5:ctx.enter_context(patch.object(engine,'collision_data',mug_parts))
        ctx.enter_context(patch.object(engine.Shape,'__init__',populate))
        ctx.enter_context(patch.object(batch,'__init__',init))
        yield

@lru_cache(maxsize=3)
def bin_walls(i):
    # Use the inner lip extents and sloped wall thickness from SDK cross sections.
    from geometry39 import geo as shape
    from itertools import product
    v,t,_=shape(i)
    tri=v[t]
    def section(z):
        a=tri.reshape(-1,3);b=np.roll(tri,-1,axis=1).reshape(-1,3)
        k=(a[:,2]<z)&(b[:,2]>z)
        a,b=a[k],b[k]
        pts=a+(b-a)*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]
        return [np.abs(pts[abs(pts[:,1-j])<42,j]) for j in (0,1)]
    top=[round(float(p.min()),2) for p in section(106.)]
    mid=section(55.)
    bottom=section(2.)
    if any(not len(x) for x in bottom):raise ValueError('No measured base section')
    result=[]
    for k,s in product((0,1),(-1,1)):
        thick=round(float(np.ptp(mid[k])),1)
        if not .5<thick<4.:raise ValueError('Ambiguous wall gauge')
        pts=[]
        for z,d in ((2.,[round(float(p.max()),2) for p in bottom]),(105.,top)):
            for off,sig in product((0.,thick),(-1,1)):
                q=[0.,0.,z];q[k]=s*(d[k]-off);q[1-k]=sig*d[1-k];pts.append(q)
        result.append(poly(np.array(pts)))
    return result

@lru_cache(maxsize=24)
def link_surface(i):
    # Estimate the strap cross section on the material away from the case and buckle.
    from geometry39 import geo as shape,links
    v,t,_=shape(i)
    bands=list(links(i))
    a,b=sorted((bands[1][2],bands[3][3]))
    bulk=v[(v[:,0]>a)&(v[:,0]<b)]
    z0,z1=np.percentile(bulk[:,2],[1,99])
    w=np.ptp(bulk[:,1])
    if not 1.<z1-z0<5. or not 14.<w<26.:raise ValueError('Unknown strap section')
    return float(w),float(z1-z0),float((z1+z0)/2)

@lru_cache(maxsize=4)
def watch_housing(i):
    from experiments.case_parts import parts,partition
    sec=partition(parts(i),4 if i==5 else 6)
    allpoints=np.vstack([p for p,_ in sec.values()]).astype(float)*1000.
    bounds=geo.bounds(allpoints)
    result={}
    for tag,(pts,faces) in sec.items():
        q=pts.astype(float)*1000.
        from .cooking import conditioned
        vertices=conditioned(q)
        if vertices is None:vertices=q
        for k in range(3):
            for mode,val in ((np.argmin,bounds[0,k]),(np.argmax,bounds[1,k])):
                j=mode(q[:,k])
                if abs(q[j,k]-val)<.0001 and abs(vertices[mode(vertices[:,k]),k]-val)>.01:
                    # Retain the exact SDK extremum without scaling the case.
                    vertices=np.vstack([vertices,q[j]])
        if np.linalg.svd(vertices-vertices.mean(0),compute_uv=False)[-1]<.75:
            # Include the nearest measured housing vertex just inside the case.
            bulk=np.vstack([x for key,(x,_) in sec.items() if key.startswith('housing')]).astype(float)*1000
            candidates=bulk[np.argsort(np.linalg.norm(bulk-vertices.mean(0),axis=1))]
            for point in candidates:
                trial=np.vstack([vertices,point])
                if np.linalg.svd(trial-trial.mean(0),compute_uv=False)[-1]>=.8:
                    vertices=trial
                    break
        result[tag]=poly(vertices[ConvexHull(vertices).vertices])
    return result

def ready(p):
    from pxr import UsdGeom as G
    from v13.build_geometry import _submit
    def write_points(v,t):
        m=G.Mesh(p)
        _submit(m,v,t)
        m.CreateExtentAttr(G.PointBased.ComputeExtent(v))
    return write_points

def adjust_components(lane):
    from pxr import UsdPhysics as P,UsdGeom as G
    for i in range(5,11):
        body=lane.st.GetPrimAtPath(lane.prefix+f'D{i:02d}')
        meshes=[p for p in body.GetChildren() if p.IsA(G.Mesh) and p.HasAPI(P.CollisionAPI)]
        if i<8:
            mapping=watch_housing(i)
            for p in meshes:ready(p)(*mapping[p.GetCustomDataByKey("sdkCaseGroup")])
        else:
            for p,part in zip(meshes,bin_walls(i),strict=True):ready(p)(*part)
    for j in range(15,39):
        w,h,z=link_surface(5+(j-15)//8)
        body=lane.st.GetPrimAtPath(lane.prefix+f'D{j:02d}')
        p=next(c for c in body.GetChildren() if c.IsA(G.Cube))
        tr,sc=G.Xformable(p).GetOrderedXformOps()
        a,b=tr.Get(),sc.Get()
        a[2]=z*.001;b[1]=w*.001;b[2]=h*.001
        tr.Set(a);sc.Set(b)

def compliant(lane,engine,first,scale,par):
    """Use a passive pressure response only on the four driven pad surfaces."""
    if not scale:return
    if scale not in (.5,1.,2.,4.):raise ValueError("Unregistered contact stiffness")
    from pxr import PhysxSchema as X,UsdPhysics as P,UsdShade
    mat=engine.material(lane.st,lane.prefix+'PadMaterial',par['grip_mu'])
    api=X.PhysxMaterialAPI.Apply(mat.GetPrim())
    k=float(scale*par['pad_spring'])
    api.CreateCompliantContactStiffnessAttr(k)
    api.CreateCompliantContactDampingAttr(float(2*np.sqrt(k*.034)))
    api.CreateCompliantContactAccelerationSpringAttr(False)
    for j in range(4):
        root=lane.st.GetPrimAtPath(lane.prefix+f'D{first+j:02d}')
        for p in root.GetChildren():
            if p.HasAPI(P.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(p).Bind(mat,materialPurpose='physics')
