"""Geometry-only alternatives. Never read a trajectory, observation or reward.

An exact spatial partition preserves the original convex envelope and volume.
The remaining smaller hulls can retain every point and triangle while changing
their submission order. PhysX sometimes uses different support vertices for
the same source depending on the order. Only the cook error drives that choice.
"""
from functools import lru_cache
import hashlib

import numpy as np
from scipy.spatial import ConvexHull
from v12.asset_geometry import support_error

DEPTH={17:{i:2 for i in range(6)},39:{i:3 for i in range(5)},5:{}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def vertices(points):
    v=np.asarray(points,dtype="<f4")
    require(v.ndim==2 and v.shape[1]==3 and len(v)>=4 and np.isfinite(v).all(),"Malformed hull")
    return v


def fingerprint(points, faces):
    """Hash point set and oriented physical triangles independent of vertex ordering."""
    p=vertices(points)
    t=np.asarray(faces,dtype=int).reshape(-1,3)
    require(t.min()>=0 and t.max()<len(p),"Invalid triangle index")
    h=hashlib.sha256(p[np.lexsort(p.T)].tobytes())
    h.update(p[t].tobytes())
    return h.hexdigest()


def split(points, depth):
    """Bisect the longest axis at the AABB center. Use true edge intersections."""
    require(type(depth) is int and 0<=depth<=3,"Invalid decomposition level")
    p=vertices(points).astype(float)
    if depth==0:
        return [p.astype('f4')]
    h=ConvexHull(p)
    tri=p[h.simplices]
    a,b=tri.reshape(-1,3),np.roll(tri,-1,axis=1).reshape(-1,3)
    axis=np.ptp(p,axis=0).argmax()
    mid=.5*(p[:,axis].max()+p[:,axis].min())
    active=(a[:,axis]-mid)*(b[:,axis]-mid)<0
    a,b=a[active],b[active]
    cuts=a+(b-a)*((mid-a[:,axis])/(b[:,axis]-a[:,axis]))[:,None]
    result=[]
    for side in (-1,1):
        side_points=np.vstack((p[(p[:,axis]-mid)*side>=0],cuts))
        q=np.unique(side_points.astype('f4'),axis=0)
        result.extend(split(q,depth-1))
    volumes=[ConvexHull(v).volume for v in result]
    require(abs(sum(volumes)-h.volume)<1e-5*h.volume,"Hull union changed volume")
    require(support_error(p,np.vstack(result))*1e3<.0002,"Hull envelope changed")
    return result


def permutations(n):
    yield np.arange(n)
    yield np.arange(n)[::-1]
    for i in range(4):
        yield np.random.default_rng(8700+i).permutation(n)


def _submit(mesh,v,t):
    from pxr import Vt
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype='f4')))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(t.size//3,3,dtype='i4')))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(t.ravel(),dtype='i4')))
    mesh.CreateSubdivisionSchemeAttr('none')


def _order(v,t,order):
    perm=list(permutations(len(v)))[order]
    return v[perm], np.argsort(perm)[t]


@lru_cache(maxsize=500)
def order_trial(points,faces,limit):
    """Use an unattached scratch USD for cooking, without starting or stepping physics."""
    from pxr import Usd,UsdUtils,UsdPhysics as P,UsdGeom as G,PhysxSchema as X,PhysicsSchemaTools
    import omni.physx
    v=np.frombuffer(points,dtype='<f4').reshape(-1,3)
    t=np.frombuffer(faces,dtype='<i4')
    stage=Usd.Stage.CreateInMemory()
    G.SetStageMetersPerUnit(stage,1.)
    cooker=omni.physx.get_physx_cooking_interface()
    keys=[]
    for i,perm in enumerate(permutations(len(v))):
        path='/Mesh'+str(i)
        mesh=G.Mesh.Define(stage,path)
        _submit(mesh,v[perm],np.argsort(perm)[t])
        prim=mesh.GetPrim()
        P.CollisionAPI.Apply(prim)
        P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        if limit is not None:X.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(limit)
        keys.append(path)
    cache=UsdUtils.StageCache.Get()
    sid=cache.Insert(stage)
    errors=[]
    try:
        for name in keys:
            def callback(status,meshes):
                require(len(meshes)==1,"Missing cook support probe")
                actual=np.asarray([list(a) for a in meshes[0].vertices])
                errors.append(float(support_error(v,actual)*1000))
            cooker.request_convex_collision_representation(sid.ToLongInt(),
                PhysicsSchemaTools.sdfPathToInt(name),False,callback)
        require(len(errors)==len(keys),"Incomplete probe batch")
    finally:
        cache.Erase(sid)
    # Ignore submicron roundoff so a tie always reuses the input order.
    best=int(np.argmin(errors))
    return (best if errors[best]+.001<errors[0] else 0),errors


def process_lane(lane,task):
    """Run during construction, before stage export and scene attachment."""
    from pxr import UsdPhysics as P,UsdGeom as G,PhysxSchema as X,UsdShade
    from v11.strict import BODIES
    data={}
    for i in range(BODIES[task]):
        path=lane.prefix+f'D{i:02d}'
        root=lane.st.GetPrimAtPath(path)
        meshes=[G.Mesh(p) for p in root.GetChildren() if p.IsA(G.Mesh) and p.HasAPI(P.CollisionAPI)]
        if not meshes:continue
        depth=DEPTH[task].get(i,0)
        origin=None
        if depth:
            require(len(meshes)==1,"Unexpected number of nominal hulls")
            mesh=meshes[0]
            v=np.asarray(mesh.GetPointsAttr().Get())
            origin=hashlib.sha256(v.tobytes()).hexdigest()
            parts=split(v,depth)
            prev=(lane.name,lane.path,lane.m)
            lane.name,lane.path=f'D{i:02d}',path
            mat,=mesh.GetPrim().GetRelationship('material:binding:physics').GetTargets()
            lane.m=UsdShade.Material.Get(lane.st,mat)
            for k,a in enumerate(parts):
                t=ConvexHull(a).simplices.astype('i4').ravel()
                if not k:
                    _submit(mesh,a,t)
                    mesh.CreateExtentAttr(G.PointBased.ComputeExtent(a))
                else:
                    lane.hull(a,t)
                    p=lane.st.GetPrimAtPath(path+'/hull%d'%(lane.cnt-1))
                    X.PhysxConvexHullCollisionAPI.Apply(p).CreateHullVertexLimitAttr(255)
                    meshes.append(G.Mesh(p))
            lane.name,lane.path,lane.m=prev
        for j,mesh in enumerate(meshes):
            v=np.asarray(mesh.GetPointsAttr().Get())
            t=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            key=str(mesh.GetPath())
            record=dict(body=i,part=j,depth=depth,source=origin,authored=fingerprint(v,t))
            limit=mesh.GetPrim().GetAttribute("physxConvexHullCollision:hullVertexLimit").Get()
            select,errors=order_trial(v.astype('<f4').tobytes(),t.astype('<i4').tobytes(),limit)
            if select:
                x,y=_order(v,t,select)
                require(fingerprint(x,y)==record["authored"],"Reordering changed source")
                _submit(mesh,x,y)
            record.update(selected=select,probe_support_mm=errors)
            data[key]=record
    return data


@lru_cache(maxsize=11)
def reference(task,i):
    if task==17:
        from scripts.real2sim.common import mesh
        x=mesh(i)[0]*.001
        p=x[np.unique(ConvexHull(x).simplices)].astype('f4')
    elif task==39:
        from v11 import watch
        watch.setup()
        from geometry39 import convex
        p=convex(i)[0]
    else:raise ValueError("No decomposition registered for this body")
    return hashlib.sha256(p.tobytes()).hexdigest(),split(p,DEPTH[task][i])


def verify(task,stage,records,cooked):
    from pxr import UsdPhysics as P,UsdGeom as G
    seen=set()
    counts={}
    actual={}
    for p in stage.Traverse():
        key=str(p.GetPath())
        if not key.startswith('/World/E000/D') or not p.IsA(G.Mesh) or not p.HasAPI(P.CollisionAPI):continue
        rec=records[key]
        body=int(p.GetParent().GetName()[1:])
        n=counts.get(body,0)
        depth=DEPTH[task].get(body,0)
        require((body,n,depth)==(rec['body'],rec['part'],rec['depth']),"Incorrect partition metadata")
        require(not G.Xformable(p).GetOrderedXformOps() and P.CollisionAPI(p).GetCollisionEnabledAttr().Get() and
                P.MeshCollisionAPI(p).GetApproximationAttr().Get()=='convexHull',"Invalid geometry transform")
        v=np.asarray(G.Mesh(p).GetPointsAttr().Get())
        t=np.asarray(G.Mesh(p).GetFaceVertexIndicesAttr().Get())
        require(fingerprint(v,t)==rec['authored'],"Authored shape changed")
        if depth:
            original,parts=reference(task,body)
            require(original==rec['source'] and len(parts)>n,"Unverified SDK source")
            ref=parts[n]
            require(np.array_equal(v[np.lexsort(v.T)],ref[np.lexsort(ref.T)]),"Partition deviates from source")
        err=float(support_error(v,np.asarray(cooked[key]))*1000)
        actual[key]=err
        selected=rec['selected']
        candidates=rec['probe_support_mm']
        require(type(selected) is int and 0<=selected<6 and len(candidates)==6 and
                np.isfinite(candidates).all() and candidates[selected]<=candidates[0]+1e-6,
                "Invalid cook probe")
        seen.add(key)
        counts[body]=n+1
    require(seen==set(records)==set(cooked),"Incorrect executed hull list")
    for i,depth in DEPTH[task].items():
        require(counts.get(i)==2**depth,"Incomplete partition")
    return dict(convex_count=len(seen),partitions={str(k):2**d for k,d in DEPTH[task].items()},
                reordered=sum(bool(row['selected']) for row in records.values()),
                max_cooked_mm=max(actual.values()),p95_cooked_mm=np.percentile(list(actual.values()),95),
                note="Source geometry and method verified. Independent asset tolerances still apply.")
