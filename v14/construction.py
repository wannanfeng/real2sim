from pathlib import Path
from experiments.io import sha

def implementation():
    base=Path(__file__).resolve().parent
    return {p.name:sha(p) for p in sorted(base.glob("*.py")) if p.stem.startswith(("worker","solver","geometry","screen","cooking","construction"))}

from contextlib import contextmanager
from unittest.mock import patch
from dataclasses import replace
import numpy as np
from experiments.io import load,write,plain
from v11 import strict,environment,scene,priors
from v12 import assets
from v13 import solver
from . import geometry,cooking

DEFAULT=dict(build={"geometry":"sdk-shell-and-yam-triangles-v1"},solver={})

def validate(task,recipe):
    if task!=17 or set(recipe)!={'solver','build'} or recipe['build']!=DEFAULT['build']:
        raise ValueError('Unregistered single-episode build')
    solver.validate(task,recipe['solver'])

def require(ok,msg):
    if not ok:raise ValueError(msg)

@contextmanager
def registered(run,ep):
    from pxr import Usd,UsdGeom as G,UsdPhysics as P
    old=scene.audit
    original=assets.src.items
    sizes=[len(geometry.parts(i)) for i in range(6)]+[1]*4
    def inventory(task,episode,env):
        require((task,episode)==(17,ep),'Different inventory requested')
        output=[]
        for item in original(task,episode,env):
            counts=tuple(sizes[i] if isinstance(i,int) and i<10 else c for i,c in zip(item.ids,item.counts,strict=True))
            output.append(replace(item,counts=counts,**(dict(provenance='Vendor triangle mesh on prescribed kinematic body') if item.kind=='finger' else {})))
        return output
    def audit(path,case,spec=None):
        require(Path(path).resolve()==(run/'construction.usdc').resolve(),'Wrong stage')
        result=old(path,case,spec)
        st=Usd.Stage.Open(str(path))
        counts=sizes+spec['digit_colliders']
        require(len(counts)==12,'Missing colliders')
        for i,n in enumerate(counts):
            root=st.GetPrimAtPath(f'/World/E000/D{i:02d}')
            shapes=[p for p in root.GetChildren() if p.HasAPI(P.CollisionAPI)]
            require(len(shapes)==n and all(P.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in shapes),'Wrong shapes')
            if i>=10:continue
            outputs=[]
            parts=geometry.parts(i) if i<6 else [geometry.fingers()[i-6]]
            for p,(vertices,faces) in zip(shapes,parts,strict=True):
                require(p.IsA(G.Mesh) and not G.Xformable(p).GetOrderedXformOps(),'Unexpected collider transform')
                m=G.Mesh(p)
                points=np.asarray(m.GetPointsAttr().Get())
                require(np.array_equal(vertices,points) and np.array_equal(faces.ravel(),np.asarray(m.GetFaceVertexIndicesAttr().Get())) and
                        np.array_equal(np.asarray(m.GetFaceVertexCountsAttr().Get()),np.full(faces.size//3,3)),'Changed SDK mesh')
                require(P.MeshCollisionAPI(p).GetApproximationAttr().Get()==('convexHull' if i<6 else 'none'),'Changed collision approximation')
                outputs.append(points)
            if i<6:result[f'body_{i}_extent_mm']=np.ptp(np.vstack(outputs).astype(float)*1000.,axis=0)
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

def inventory(ep,run,env):
    with registered(run,ep):
        return assets.evaluate(17,ep,env,run)

def measure(task,mod,ep,run,env,recipe):
    validate(task,recipe)
    with registered(run,ep):
        return strict.measure(task,mod,ep,run,env["model"])

def solve(task,mod,ep,out,env,recipe):
    validate(task,recipe)
    environment.validate(task,ep,env)
    priors.validate(priors.catalogue(mod.case(ep)),env['model'])
    mod.setup(ep)
    import press_env
    write(out/"environment.json",env)
    write(out/"construction.json",recipe)
    with geometry.apply(press_env),patch.object(assets,'capture',cooking.capture),assets.capture_run(task,ep,out),solver.apply(task,recipe["solver"]):
        mod.solve(ep,out,env["model"])
    write(out/"active.json",solver.readback(task,out,recipe["solver"]))
    return measure(task,mod,ep,out,env,recipe)

def readback(task,ep,run,recipe):
    validate(task,recipe)
    require((run/'finger-rays.json').is_file(),'Missing scene queries')
    return solver.readback(task,run,recipe["solver"])

def evaluate(task,ep,env,run,settings):
    validate(task,dict(build=settings,solver={}))
    return inventory(ep,run,env)
