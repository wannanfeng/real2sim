"""Bridge the registered sensor readers to the common mixed triangle / convex scene."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
from pathlib import Path
import csv,hashlib
import numpy as np
from experiments.io import load,write,sha,plain
from experiments import cooked
from v11 import strict,environment,hang,watch
from v12 import assets,asset_geometry as geo
from v14 import cooking
from . import geometry

def mug_snapshot(batch,folder):
    from pxr import UsdGeom as G
    folder=Path(folder)
    captures=load(folder/assets.COOK)['meshes']
    mesh={}
    receipts={}
    for key,vals in captures.items():
        p=batch.st.GetPrimAtPath(key)
        tag=p.GetCustomDataByKey('section')
        name=p.GetParent().GetName()+'_'+tag
        before=np.array(G.Mesh(p).GetPointsAttr().Get()).astype(float)*1000.
        after=np.array(vals)*1000.
        err=geo.support_error(before,after)
        if name in receipts:raise ValueError("Duplicate shape name")
        receipts[name]=[len(before),len(after),err]
        mesh[name]=vals
    write(folder/'cooked.json',mesh)
    write(folder/'geometry.json',dict(parts=len(mesh),supports=receipts,
        mass=batch.body.get_masses()[batch.order],inertia=batch.body.get_inertias()[batch.order],
        com=batch.body.get_coms()[batch.order],raycast_sha256=sha(folder/'finger-rays.json')))

def watch_snapshot(stage,sid,out):
    record=load(out/assets.COOK)
    write(out/'cooked.json',{k:v for k,v in record['meshes'].items() if int(k.split('/')[-2][1:]) in (5,6,7)})

def watch_contacts(folder,poses):
    """Actual contacted plate triangles and cooked case surfaces at pre-step poses."""
    from experiments.surface import Surface,local
    path=folder/'cooked.json'
    shapes=load(path)
    mesh={}
    with (folder/'pad_points.csv').open() as stream:
        rows={}
        for r in csv.DictReader(stream):
            step=(int(r['frame'])-1)*8+int(r['step'])
            if step>=len(poses) or float(r['impulse_Ns'])<=1e-6:continue
            i,j=int(r['i']),int(r['j'])
            a,b=r['shape_a'],r['shape_b']
            if j in range(11,15):i,j,a,b=j,i,b,a
            if i not in range(11,15) or j not in (5,6,7):continue
            key='/World/E000/'+b
            if key not in shapes or not b.startswith(f'D{j:02d}/') or not a.startswith(f'D{i:02d}/'):
                raise ValueError('Contact has no matching active surface')
            rows.setdefault((i,j,key),[]).append([step,*[float(r[k+'_mm']) for k in 'xyz'],float(r['sep_mm'])])
    stats={}
    for (i,j,key),r in rows.items():
        data=np.asarray(r)
        tick=data[:,0].astype(int)
        v,t=geometry.source.fingers()[i-11]
        if i not in mesh:mesh[i]=Surface(v[t].astype(float)*1000.)
        pad=mesh[i].distance(local(data[:,1:4],poses[tick,i]))
        hull=Surface(geo.surface([np.array(shapes[key])*1000.]))
        case=hull.distance(local(data[:,1:4],poses[tick,j]))
        stats[f'D{i:02d}:'+key.split('/')[-1]]=dict(samples=len(data),first_frame=tick.min()/8.,last_frame=tick.max()/8.,
           p95_pad_witness_mm=np.percentile(pad,95),p95_case_witness_mm=np.percentile(case,95),
           median_reported_separation_mm=np.median(data[:,4]))
    return plain(dict(status='sampled',source=sha(path),pairs=stats,missing_pairs=[],
                      method='Pre-step point distances to original pad triangles and actual cooked convex parts.'))

@contextmanager
def construct(task,ep,out,scale):
    motion=strict.motion
    @contextmanager
    def scene(e,directory,obs,physical,engine,first,steps):
        if (e,Path(directory),first,steps)!=(ep,Path(out),strict.FINGERS[task],strict.STEPS[task]):
            raise ValueError('Unexpected task metadata')
        with ExitStack() as ctx:
            ctx.enter_context(geometry.apply(task,engine,scale))
            if task==5:
                ctx.enter_context(patch.object(physical,'cooked',mug_snapshot))
                reset=engine.World.reset
                def group_base(world,*args,**kw):
                    state=reset(world,*args,**kw)
                    # Keep every physical substep. Label base sectors by the same
                    # logical part, so any one of them invalidates free suspension.
                    refs=list(world.parts)
                    base=refs.index((0,'base'))
                    for key,index in list(world.ix.items()):
                        i,name=refs[index]
                        if i==0 and name.startswith('base_'):world.ix[key]=base
                    write(Path(out)/'logical-parts.json',dict(physical=refs,logical=list(world.ix.values())))
                    return state
                ctx.enter_context(patch.object(engine.World,'reset',group_base))
            ctx.enter_context(motion(e,directory,obs,physical,engine,first,steps))
            yield
    with patch.object(strict,'motion',scene),patch.object(cooked,'snapshot',watch_snapshot):
        yield

@contextmanager
def measurement(task):
    with ExitStack() as ctx:
        if task==5:
            from .contact_mug import readout
            ctx.enter_context(patch.object(hang,'_readout',readout))
        if task==39:
            ctx.enter_context(patch.object(cooked,'compare',watch_contacts))
            ctx.enter_context(patch.object(watch,'check_mechanics',check_mechanics))
        yield

def check_mechanics(ep,out,par):
    """Read back case partitions, all body masses and all 24 passive drive coefficients."""
    from pxr import Usd, UsdPhysics as P
    stage=Usd.Stage.Open(str(out/"construction.usdc"))
    expected_mass=np.asarray(load(watch.source(ep)/"inertia.json")["mass"],float).reshape(39)
    bodies=[stage.GetPrimAtPath(f"/World/E000/D{i:02d}") for i in range(39)]
    np.testing.assert_allclose([P.MassAPI(b).GetMassAttr().Get() for b in bodies],expected_mass,rtol=1e-6,atol=1e-9)
    slabs={f"housing_{side}_{k}" for side in (-1,1) for k in range(4)}
    for i in (5,6,7):
        tags=[p.GetCustomDataByKey("sdkCaseGroup") for p in bodies[i].GetChildren() if p.HasAPI(P.CollisionAPI)]
        if (None in tags or len(set(tags))!=len(tags) or len(tags)!=(14 if i==5 else 16)
                or not (slabs if i==5 else {f"housing_{j}" for j in range(6)})<=set(tags)):
            raise ValueError("Wrong registered watch partition")
    for i in range(15,39):
        obj,link=divmod(i-15,8)
        lug=link in (0,5)
        p=par["black_lug"] if obj==0 else par
        k=p["lug_spring"] if lug else par["strap_k_Nm_per_rad"][obj]
        c=p["lug_damp"] if lug else par["strap_d_Nms_per_rad"][obj]
        joint=P.RevoluteJoint(stage.GetPrimAtPath(f"/World/E000/Bend{i}"))
        drive=P.DriveAPI(joint.GetPrim(),"angular")
        actual=[drive.GetStiffnessAttr().Get(),drive.GetDampingAttr().Get()]
        np.testing.assert_allclose(actual,np.deg2rad([k,c]),rtol=1e-6,atol=1e-12)


