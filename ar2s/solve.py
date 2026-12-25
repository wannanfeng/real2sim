"""Dynamic arm simulation using the verified vendor model and constructed shapes."""
from pathlib import Path
from dataclasses import replace
import hashlib
import numpy as np

from . import scene,robot
from .source import load,write,sha,vendor

HZ=600
STEP=HZ//30


def make(t,c,q0,cal,control):
    from pxr import Usd,UsdGeom as G,UsdPhysics as P,PhysxSchema as X,Gf
    s=Usd.Stage.CreateInMemory()
    G.SetStageUpAxis(s,'Z')
    G.SetStageMetersPerUnit(s,1.)
    P.SetStageKilogramsPerUnit(s,1.)
    s.SetDefaultPrim(G.Xform.Define(s,'/World').GetPrim())
    phys=P.Scene.Define(s,'/World/Physics')
    phys.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    phys.CreateGravityMagnitudeAttr(9.81)
    a=X.PhysxSceneAPI.Apply(phys.GetPrim())
    a.CreateEnableGPUDynamicsAttr(False)
    a.CreateBroadphaseTypeAttr('MBP')
    a.CreateSolverTypeAttr('TGS')
    a.CreateTimeStepsPerSecondAttr(HZ)
    b=scene.Maker(s)
    b.material('Arm',.55)
    b.material('Pad',1.)
    b.mat=b.material('Wood',.55)
    b.name='table'
    b.x=b.y=b.z=b.yaw=0.
    w,h=c['table']
    from pxr import UsdGeom
    b.path='/World/Worktop'
    UsdGeom.Xform.Define(s,b.path)
    b.piece('box',[w/2,h/2,-.015],[w,h,.03],(.93,.935,.91))
    for name,obj in c['objects'].items():
        b.add(name,obj)
    station=robot.author(s,t,cal['mount'],q0,HZ,control)
    masses={}
    for prim in s.Traverse():
        if prim.HasAPI(P.RigidBodyAPI):
            if P.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get():
                raise ValueError('Kinematic override')
            masses[str(prim.GetPath())]=P.MassAPI(prim).GetMassAttr().Get()
        if any(v.GetNumTimeSamples() for v in prim.GetAttributes()):
            raise ValueError('Animated input USD')
    return s,dict(hz=HZ,objects=b.members,labels=b.names,station=station,
                  masses=masses,shapes=b.shapes,contact_scope='all',construction='Original analytic assemblies and public YAM model')


def run(st,assembly,task,a,q0,out,control):
    from pxr import UsdUtils,PhysicsSchemaTools,UsdPhysics as P
    import omni.physx
    import omni.physics.tensors as tensors
    cache=UsdUtils.StageCache.Get()
    sid=cache.Insert(st)
    sim=omni.physx.get_physx_simulation_interface()
    sim.attach_stage(sid.ToLongInt())
    world=props=agent=None
    n,m=len(a),len(assembly['labels'])
    log={key:[] for key in ['q','velocity','torque','fingers','target','robot']}
    commands=np.empty((n,STEP,14),np.float32)
    states=np.empty((n,STEP,m,7),np.float32)
    impacts=[]
    targets=np.empty_like(commands)
    feedback=np.empty((n,STEP,2),np.float64)
    drive=np.empty((n,STEP,16),np.float32)
    gravity=np.empty_like(drive)
    loaded='j2_loss' in assembly['station']['motor_model']
    more={'omega2':np.empty((n,STEP,2),np.float32)} if loaded else {}
    links=np.empty((n,STEP,4,7),np.float32)
    try:
        def advance():
            nonlocal tick
            tick+=1
            sim.simulate(1./HZ,tick/HZ)
            sim.fetch_results()
        tick=0
        advance()
        world=tensors.create_simulation_view('numpy',sid.ToLongInt())
        props=world.create_rigid_body_view('/World/Props/*')
        paths=[s.split('/')[-1] for s in props.prim_paths]
        if sorted(paths)!=sorted(assembly['labels']):
            raise ValueError('Missing actors '+str(paths))
        ix=[paths.index(k) for k in assembly['labels']]
        live=props.get_masses().reshape(-1)[ix]
        if not np.allclose(live,[assembly['masses']['/World/Props/'+k] for k in assembly['labels']],rtol=1e-5,atol=1e-8):
            raise ValueError('Incorrect imported masses')
        agent=robot.Driver(world,task,q0,HZ,control,loaded)
        pads=world.create_rigid_body_view('/World/E000/D*')
        pad_order=np.argsort(pads.prim_paths)
        if len(pad_order)!=4:
            raise ValueError('Incomplete YAM pads')
        names={}
        for prim in st.Traverse():
            if prim.HasAPI(P.CollisionAPI):
                path=str(prim.GetPath())
                names[PhysicsSchemaTools.sdfPathToInt(path)]=path
        # No commands are inserted. During initialization the fixed drives
        # hold the measured reset and gravity settles the objects for 0.25 s.
        for _ in range(HZ//4-1):
            advance()
        start=props.get_transforms()[ix].copy()
        for row,u in enumerate(a):
            for j in range(STEP):
                agent.advance(u)
                commands[row,j]=agent.controller.raw
                targets[row,j]=agent.controller.target
                feedback[row,j]=agent.jaw_measured
                if loaded:
                    more['omega2'][row,j]=agent.omega2
                drive[row,j]=agent.setpoint.ravel()
                gravity[row,j]=agent.gravity.ravel()
                advance()
                states[row,j]=props.get_transforms()[ix]
                links[row,j]=pads.get_transforms()[pad_order]
                heads,pts=sim.get_contact_report()[:2]
                for h in heads:
                    if not h.num_contact_data:
                        continue
                    x,y=names[h.collider0],names[h.collider1]
                    first=h.contact_data_offset
                    impulse=0.
                    nearest=pts[first]
                    for i in range(first,first+h.num_contact_data):
                        if pts[i].separation<nearest.separation:
                            nearest=pts[i]
                        v=pts[i].impulse
                        ix1,iy1,iz1=v
                        impulse+=(ix1*ix1+iy1*iy1+iz1*iz1)**.5
                    if impulse>1.e-7:
                        impacts.append((row*STEP+j,x,y,impulse,tuple(nearest.position),nearest.separation))
            r=agent.read()
            for key in log:
                log[key].append(r[key].copy())
        if not np.array_equal(commands,np.repeat(a[:,None,:],STEP,axis=1)):
            raise ValueError('Changed controller input')
        if not np.isfinite(states).all() or not all(np.isfinite(x).all() for x in log.values()):
            raise ValueError('Unstable state')
        np.savez_compressed(out/'states.npz',pose=states[:,-1],commands=commands[:,0],initial=start,**log)
        np.savez_compressed(out/'steps.npz',inputs=commands,pose=states,hz=HZ,
                            pads=links,target=targets,drive=drive,gravity=gravity,feedback=feedback,**more)
        step,x,y,z,pt,dist=zip(*impacts) if impacts else ([],)*6
        np.savez_compressed(out/'contacts.npz',step=np.array(step,int),a=np.array(x,str),b=np.array(y,str),impulse=np.array(z,float),
                            point=np.asarray(pt,'f4').reshape(-1,3),separation=np.asarray(dist,'f4'))
    finally:
        agent=props=world=pads=None
        sim.detach_stage()
        cache.Erase(sid)


def job(req):
    folder=Path(req['evidence'])
    out=Path(req['out'])
    out.mkdir(exist_ok=False,parents=True)
    vendor()
    if sha(folder/'episode.json')!=req['metadata'] or sha(folder/'observed.npz')!=req['signals']:
        raise ValueError('Source fingerprint mismatch')
    meta=load(folder/'episode.json')
    t=meta['task']
    with np.load(folder/'observed.npz',allow_pickle=False) as z:
        a=z['action']
        q0=z['q'][0]
    if a.dtype!=np.float32 or hashlib.sha256(a.tobytes()).hexdigest()!=meta['action_sha256']:
        raise ValueError('Wrong raw action')
    a.setflags(write=False)
    c=req['configuration']
    template,calibration=scene.build_config(meta,req['clicks'])
    scene.validate(c,template)
    from .station import profile
    cal=profile()
    if cal!=req['profile']:
        raise ValueError('Station changed')
    if req.get('servo','bounded') not in ('bounded','reference'):
        raise ValueError('Unknown jaw controller')
    control=robot.Control(jaw_anti_windup=req.get('servo','bounded')=='bounded')
    if req['mode']=='unity':
        control=replace(control,gravity_factor=(1.,)*8)
    elif req['mode'] in ('identified','loaded'):
        gains=req['identification']['gravity_factor']
        if len(gains)!=8 or not all(type(x) in (float,int) and np.isfinite(x) and x>0 for x in gains):
            raise ValueError('One static positive coefficient per actuator required')
        if any(gains[i]!=1 for i in [0,4,5,6,7]):
            raise ValueError('Unidentified actuator')
        control=replace(control,gravity_factor=tuple(gains))
    elif req['mode']!='vendor':
        raise ValueError('Unsupported profile')
    st,assembly=make(t,c,q0,cal,control)
    if req['mode']=='loaded':
        assembly['station']['motor_model']['j2_loss']={
            'model':'Shared viscous torque before saturation, proportional to simulated velocity',
            'b_max':6.,'gravity_scale':10.,'exponent':2}
    write(out/'construction.json' ,dict(assembly,configuration=c,calibration=calibration,profile=cal,mode=req['mode'],identification=req.get('identification')))
    if not st.GetRootLayer().Export(str(out/'construction.usdc')):
        raise RuntimeError('Cannot export stage')
    run(st,assembly,t,a,q0,out,control)
    return dict(hashes={x.name:sha(x) for x in out.iterdir() if x.is_file()})
