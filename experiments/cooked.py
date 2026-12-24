"""PhysX convex shape readback and independent contact-pair separation diagnostics."""
from pathlib import Path
from functools import lru_cache
import csv
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .io import load, write, plain, sha
from .surface import Surface, local


def snapshot(stage, stage_id, out):
    """Read from the active stage after settle. There is no extra solve step."""
    from pxr import UsdPhysics, UsdGeom, PhysicsSchemaTools
    import omni.physx
    cook=omni.physx.get_physx_cooking_interface()
    meshes={}
    for i in (5,6,7,11,12,13,14):
        p=stage.GetPrimAtPath(f"/World/E000/D{i:02d}")
        for child in p.GetChildren():
            if not child.IsA(UsdGeom.Mesh) or not child.HasAPI(UsdPhysics.CollisionAPI):
                continue
            path=str(child.GetPath())
            def read(status, chunks):
                if len(chunks)==1:
                    meshes[path]=[list(v) for v in chunks[0].vertices]
            cook.request_convex_collision_representation(stage_id,PhysicsSchemaTools.sdfPathToInt(path),False,read)
            if path not in meshes:
                raise RuntimeError(f"Missing cooked representation for {path}")
            if i>=11:
                break
    write(out/"cooked.json", meshes)


class Hull:
    def __init__(self,vertices_mm):
        self.v=np.asarray(vertices_mm,float)
        h=ConvexHull(self.v)
        self.normals=h.equations[:,:3]
        t=h.simplices
        e=np.unique(np.sort(np.stack((t.ravel(),np.roll(t,1,axis=1).ravel()),1),axis=1),axis=0)
        self.edges=self.v[e[:,0]]-self.v[e[:,1]]
        self.surface=Surface(self.v[t])


def signed_separation_mm(a,b,pose):
    """Largest separating-axis projection. Positive values lower-bound Euclidean distance."""
    ra,rb=Rotation.from_quat(pose[:,3:]).as_matrix()
    p=a.v@ra.T
    q=b.v@rb.T+(pose[1,:3]-pose[0,:3])*1000
    cross=np.cross((a.edges@ra.T)[:,None,:],(b.edges@rb.T)[None,:,:]).reshape(-1,3)
    axes=np.vstack([a.normals@ra.T,b.normals@rb.T,cross])
    lengths=np.linalg.norm(axes,axis=1)
    use=lengths>1.e-10
    axes=axes[use]/lengths[use,None]
    best=-np.inf
    for start in range(0,len(axes),4096):
        axis=axes[start:start+4096].T
        pa,pb=p@axis,q@axis
        best=max(best,(pa.min(0)-pb.max(0)).max(),(pb.min(0)-pa.max(0)).max())
    return float(best)


def compare(folder, poses):
    """Sample one pre-step per recorded frame and the first occurrence of every pair."""
    path=Path(folder)/"cooked.json"
    if not path.exists() or not (folder/"pad_points.csv").exists():
        return {"status":"unavailable"}
    raw={k.split("/E000/")[-1]:v for k,v in load(path).items()}
    @lru_cache(None)
    def hull(k):
        return Hull(np.asarray(raw[k],float)*1000.)
    by_step={}
    skipped=set()
    seen=set()
    with (folder/"pad_points.csv").open() as stream:
        for r in csv.DictReader(stream):
            step=(int(r["frame"])-1)*8+int(r["step"])
            if step>=len(poses) or float(r["impulse_Ns"])<=1e-6:
                continue
            i,j=int(r["i"]),int(r["j"])
            a,b=r["shape_a"],r["shape_b"]
            if j in range(11,15):
                i,j,a,b=j,i,b,a
            if i not in range(11,15) or j not in (5,6,7):
                continue
            if a not in raw or b not in raw:
                skipped.add((a,b))
                continue
            if step%8 and (a,b) in seen:
                continue
            seen.add((a,b))
            by_step.setdefault((a,b,i,j,step),[]).append(r)
    groups={}
    for (a,b,i,j,step),records in by_step.items():
        point=np.asarray([[float(r[k+"_mm"]) for k in "xyz"] for r in records])
        pos=poses[step,[i,j]]
        sa,sb=hull(a),hull(b)
        sep=signed_separation_mm(sa,sb,pos)
        d=sa.surface.distance(local(point,np.repeat(pos[:1],len(point),axis=0)))
        groups.setdefault(f"D{i:02d}-D{j:02d}",[]).append(
            [step/8.,sep,min(float(r["sep_mm"]) for r in records),d.max()])
    stats={}
    for key,rows in groups.items():
        data=np.array(rows)
        stats[key]=dict(samples=len(data), first_frame=data[:,0].min(),last_frame=data[:,0].max(),
                        median_signed_projection_mm=np.median(data[:,1]),
                        p95_signed_projection_mm=np.percentile(data[:,1],95),
                        maximum_signed_projection_mm=data[:,1].max(),
                        median_reported_separation_mm=np.median(data[:,2]),
                        p95_pad_witness_mm=np.percentile(data[:,3],95))
    return plain(dict(status="sampled",source=sha(path),missing_pairs=sorted(skipped),pairs=stats))
