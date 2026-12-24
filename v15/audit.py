"""Source-derived inventories and independent runtime surface readback."""
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path
import numpy as np
from experiments.io import load,sha
from v11 import scene,strict,hang,watch
from v12 import assets
from v14 import cooking
from . import geometry

def require(ok,why):
    if not ok:raise ValueError(why)

def expected(task):
    solids={}
    if task==5:
        with hang._modules():
            for i in range(3):solids[i]=[(v,t) for _,v,t in geometry.mug_parts(i)]
    elif task==39:
        watch.setup()
        for i in range(5):solids[i]=geometry.watch_parts(i)
        for i in range(5,8):solids[i]=list(geometry.watch_housing(i).values())
        for i in range(8,11):solids[i]=geometry.bin_walls(i)
    elif task==17:
        for i in range(6):solids[i]=geometry.source.parts(i)
    else:raise ValueError('No geometry adapter')
    for k,(v,t) in enumerate(geometry.source.fingers()):solids[strict.FINGERS[task]+k]=[(v,t)]
    return solids

@contextmanager
def registered(task,ep,run,env):
    from pxr import Usd,UsdGeom as G,UsdPhysics as P
    old=scene.audit
    original=assets.src.items
    solids=expected(task)
    first=strict.FINGERS[task]
    def inventory(t,episode,state):
        require((t,episode)==(task,ep),'Different inventory requested')
        output=[]
        for item in original(t,episode,state):
            counts=tuple(len(solids[i]) if i in solids and i<first+4 and not(t==39 and 8<=i<11) else c
                         for i,c in zip(item.ids,item.counts,strict=True))
            output.append(replace(item,counts=counts,**(dict(provenance='Vendor triangles on kinematic body') if item.kind=='finger' else {})))
        return output
    items=inventory(task,ep,env)
    counts={j:c for item in items for j,c in zip(item.ids,item.counts,strict=True) if isinstance(j,int)}
    require(set(counts)==set(range(strict.BODIES[task])),'Incomplete body inventory')
    st=Usd.Stage.Open(str(run/'construction.usdc'))
    extents={}
    for i,n in sorted(counts.items()):
        root=st.GetPrimAtPath(f'/World/E000/D{i:02d}')
        shapes=[p for p in root.GetChildren() if p.HasAPI(P.CollisionAPI)]
        require(len(shapes)==n and all(P.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in shapes),'Wrong shapes on '+str(root.GetPath()))
        meshes=[p for p in shapes if p.IsA(G.Mesh)]
        for p,(vertices,faces) in zip(meshes,solids.get(i,()),strict=True):
            require(not G.Xformable(p).GetOrderedXformOps(),'Unexpected collider transform')
            m=G.Mesh(p)
            require(np.array_equal(vertices,np.asarray(m.GetPointsAttr().Get())) and
                    np.array_equal(faces.ravel(),np.asarray(m.GetFaceVertexIndicesAttr().Get())) and
                    np.array_equal(np.asarray(m.GetFaceVertexCountsAttr().Get()),np.full(faces.size//3,3)),'Changed SDK mesh '+str(p.GetPath()))
            require(P.MeshCollisionAPI(p).GetApproximationAttr().Get()==('none' if first<=i<first+4 else 'convexHull'),'Changed shape type')
        if task==17 and i<6:extents[f'body_{i}_extent_mm']=np.ptp(np.vstack([v for v,_ in solids[i]]).astype(float)*1000.,axis=0)
    def audit(path,case,spec=None):
        require(Path(path).resolve()==(run/'construction.usdc').resolve(),'Different stage')
        result=old(path,case,spec)
        result.update(extents)
        # Above, every active shape was matched to the constructor-specific inventory.
        result['active_colliders']=True
        return result
    class Scene(assets._Scene):
        def check(self,item,row):
            if item.kind!='finger':return super().check(item,row)
            i,=item.ids
            body=self.stage.GetPrimAtPath(f'/World/E000/D{i:02d}')
            self._rigid(body,item.mass[0],True)
            p,=[p for p in body.GetChildren() if p.HasAPI(P.CollisionAPI)]
            require(not any(a.GetNumTimeSamples() for a in p.GetAttributes()),'Animated finger collision')
            self._material(p,item.mu[0])
            assets._match(self.mass[i],item.mass[0],'PhysX finger mass')
            mesh=G.Mesh(p)
            pts=np.asarray(mesh.GetPointsAttr().Get())
            faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
            require(np.array_equal(pts[faces],(item.tri*.001).astype('f4')),'Vendor triangles mismatch')
            record=load(run/'finger-rays.json')[str(p.GetPath())]
            projections,contact,failures=cooking.audit_rays(item.tri,record,int(item.name[-1]))
            worst=max(p['peak_mm'] for p in projections.values())
            if worst>assets.geo.PAD_COOK_MM:failures.append('max axial error')
            row['metrics'].update(geometry=dict(triangles=len(faces),projections=projections),
                dynamic_role='kinematic',active_pad=contact,measured_mass_kg=[self.mass[i]],
                active_shape_readback='PhysX scene queries along six directions and exact USD triangle comparison',
                max_ray_error_mm=worst,ray_limit_mm=assets.geo.PAD_COOK_MM)
            row.update(status='fail' if failures else 'pass',reason=', '.join(failures) or 'Vendor skin and active closing face verified.')
    with patch.object(scene,'audit',audit),patch.object(assets.src,'items',inventory),patch.object(assets,'_Scene',Scene):
        yield

def evaluate(task,ep,env,run,settings):
    with registered(task,ep,run,env):
        return assets.evaluate(task,ep,env,run)

def preflight(task,ep,env):
    """Describe the exact requested source inventory before the first solver step."""
    source=assets.evaluate(task,ep,env)
    if source['status']!='pass':return source
    solids=expected(task)
    items={a.name:a for a in assets.src.items(task,ep,env)}
    for row in source['rows']:
        item=items[row['object']]
        counts=[len(solids[i]) if i in solids and not(task==39 and 8<=i<11) else count for i,count in zip(item.ids,item.counts,strict=True)]
        row['metrics']['shapes_per_body']=counts
        if item.kind=='finger':row['metrics']['provenance']='Vendor triangles on kinematic body'
    return source
