from pathlib import Path
from experiments.io import load,write,sha,plain
from v12 import assets,asset_geometry as geo
import numpy as np
from . import geometry

def capture(stage, stage_id, out):
    from pxr import UsdPhysics as P, UsdGeom as G, PhysicsSchemaTools
    import omni.physx
    cooker=omni.physx.get_physx_cooking_interface()
    meshes={}
    fingers={}
    for p in stage.Traverse():
        path=str(p.GetPath())
        if not path.startswith(assets.BASE+'D') or not p.IsA(G.Mesh) or not p.HasAPI(P.CollisionAPI):continue
        if P.MeshCollisionAPI(p).GetApproximationAttr().Get()=='none':
            fingers[path]=rays(stage,p)
            continue
        def save(status,chunks,name=path):
            if len(chunks)==1:meshes[name]=[list(v) for v in chunks[0].vertices]
        cooker.request_convex_collision_representation(stage_id,PhysicsSchemaTools.sdfPathToInt(path),False,save)
        if not meshes.get(path):raise ValueError('Missing cook '+path)
    write(out/'finger-rays.json',fingers)
    return meshes

def rays(stage,p):
    from pxr import UsdGeom as G
    import omni.physx
    sq=omni.physx.get_physx_scene_query_interface()
    path=str(p.GetPath())
    tf=np.asarray(G.XformCache().GetLocalToWorldTransform(p))
    v=np.array(G.Mesh(p).GetPointsAttr().Get())*1000.
    box=geo.bounds(v)
    # Two independent queries per line. Filter by the actual shape path.
    n=geo.GRID
    distances=np.full((3,2,n*n),np.nan)
    hits=[]
    def receive(hit):
        if hit.collision==path:hits.append(hit.distance)
        return True
    for j in range(3):
        xy=[(j+1)%3,(j+2)%3]
        q=np.zeros((n*n,3))
        a=np.arange(n*n)
        q[:,xy]=box[0,xy]+np.column_stack((a%n+.5,a//n+.5))*np.ptp(box,axis=0)[xy]/n
        for d,sign in enumerate((1,-1)):
            z=box[d,j]-sign*2.
            q[:,j]=z
            direction=(tf[j,:3]*sign).tolist()
            for k,start in enumerate((q@tf[:3,:3]*.001+tf[3,:3]).tolist()):
                hits.clear()
                sq.raycast_all(start,direction,.14,receive,True)
                if hits:distances[j,d,k]=z+sign*1000.*min(hits)
    # Store distances as float32 mm plus explicit miss values.
    import base64,zlib
    return dict(n=n,shape=list(distances.shape),hits=int(np.isfinite(distances).sum()),
        data=base64.b64encode(zlib.compress(distances.astype('<f4').tobytes())).decode())

def audit_rays(tri,record,side):
    """Validate the visible skin and the closing face at reset against vendor triangles."""
    import base64,zlib
    n=geo.GRID
    if record["n"]!=n:raise ValueError("Incomplete scene queries")
    a=np.frombuffer(zlib.decompress(base64.b64decode(record['data'])),dtype='<f4').reshape(3,2,n*n)
    if np.isfinite(a).sum()!=record['hits']:raise ValueError("Query count mismatch")
    box=geo.bounds(tri.reshape(-1,3))
    projections={}
    limits=geo.LIMITS["finger"]
    failures=[]
    for j in range(3):
        ref=np.stack(geo._raster(tri,j,box,n))
        if not (np.isfinite(a[j,0])==np.isfinite(a[j,1])).all():
            failures.append("one-sided rays")
        v,w=np.isfinite(ref),np.isfinite(a[j])
        diff=a[j]-ref
        overlap=v&w
        if not overlap.any():raise ValueError("No runtime surface")
        q=np.abs(diff[overlap])
        data=dict(extra_fraction=(w&~v).sum()/v.sum(),missing_fraction=(v&~w).sum()/v.sum(),
                  p95_mm=np.percentile(q,95),peak_mm=q.max(),common=int(overlap.sum()))
        if any(data[k]>limits[k] for k in ("extra_fraction","missing_fraction","p95_mm")):failures.append("xyz"[j])
        projections["xyz"[j]]=data
        if j==0:
            height=box[0,2]+(np.arange(n*n)//n+.5)*np.ptp(box,axis=0)[2]/n
            valid=(height>=-4.5)&(height<=13.)&overlap[1-side]
            dist=diff[1-side,valid]*(1. if side==0 else -1.)
            if not len(dist):raise ValueError("Missing working face")
            contact=dict(common_rays=int(len(dist)),p95_abs_mm=np.percentile(abs(dist),95),
                         median_inward_mm=np.median(dist),max_inward_mm=max(0.,dist.max()),
                         max_outward_mm=max(0.,-dist.min()),p95_limit_mm=limits["p95_mm"])
            if contact["p95_abs_mm"]>contact['p95_limit_mm']:failures.append("active pad")
    return projections,contact,failures
