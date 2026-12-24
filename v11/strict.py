"""Trajectory lock for the registered two-arm RoboDojo studies.

Recorded samples are hard constraints. Intermediate robot poses are computed
from interpolated joint values. No object transform is sent to the solver.
"""
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch
import hashlib
import numpy as np
from . import environment

from experiments.io import load, sha, plain

FINGERS={17:6,39:11,5:3}
STEPS={17:8,39:8,5:16}
BODIES={17:12,39:39,5:7}
RULES=dict(source="observation.state",mode="strict-state",rate_hz=30,
           interpolation="piecewise linear at physics substeps, exact recorded knots",
           joint_error_rad=0.,gripper_error=0.,hold_frames=0,
           max_position_error_mm=.01,max_rotation_error_deg=.005,
           robot="Kinematic FK shells and four kinematic collision pads. No reaction-driven robot drift.",
           objects="Dynamic PhysX bodies. No prescribed trajectories, assistance, overrides or resets.")


def require(flag,reason):
    if not flag:
        raise ValueError("Strict replay: "+reason)


def source(path):
    with np.load(path,allow_pickle=False) as data:
        q=np.asarray(data["q"],dtype=np.float64)
        t=np.asarray(data["t"],dtype=np.float64)
    require(q.ndim==2 and q.shape[1]==14 and len(q)>=2 and np.isfinite(q).all(),"invalid recorded state")
    require(t.shape==(len(q),) and np.allclose(t,np.arange(len(q))/30,atol=1e-5,rtol=0),"invalid 30 Hz timestamps")
    return q


def signature(q):
    return hashlib.sha256(np.ascontiguousarray(q,dtype="<f8").tobytes()).hexdigest()


def interpolate(q,sub):
    require(type(sub) is int and sub in (8,16),"unregistered substep count")
    whole=np.empty(((len(q)-1)*sub+1,14),float)
    whole[::sub]=q
    for n in range(1,sub):
        whole[n::sub]=(q[:-1]*(sub-n)+q[1:]*n)/sub
    return whole


def kinematics(q,sub,offset):
    from arm21 import forward,encode
    a=interpolate(q,sub)
    # Bound the memory footprint for long trajectories.
    x=[];tcp=[]
    for i in range(0,len(a),512):
        t,mats=forward(a[i:i+512],offset)
        tcp.append(t[::sub])
        x.append(encode(mats))
    return np.concatenate(tcp),np.concatenate(x)


def check_commands(q,q0,u):
    require(np.array_equal(q0,q[0]),"initial robot sample changed")
    require(np.array_equal(u,q[1:]),"command differs from the measured follower or contains an extension")


@contextmanager
def motion(ep,out,obs_path,physical_module,engine_module,pad_start,substeps):
    """Scope the old task's solver to one strict, uninterrupted job.

    Stage construction keeps the original finger hulls, materials and body
    slots. Only the robot driver changes. No force-limited wrist servo remains.
    """
    q=source(obs_path)
    require(len(q)>1 and pad_start in FINGERS.values(),"unknown robot")
    logs=[]
    expected=None
    batch=engine_module.Batch
    old_step=batch.step
    def locked_path(q0,u,params):
        nonlocal expected
        require(expected is None,"multiple robot paths")
        check_commands(q,q0,u)
        tips,expected=kinematics(q,substeps,params["offset"])
        return q.copy(),tips,expected
    def wrist(self,k,par):
        from pxr import UsdPhysics as P
        require(0<=k<4,"invalid pad index")
        prim=self.st.GetPrimAtPath(self.prefix+f"D{pad_start+k:02d}")
        require(prim and prim.HasAPI(P.RigidBodyAPI),"missing pad")
        P.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    def capture(b):
        if not logs:
            require(b.n==1 and np.all(b.offset==0) and b.slot.shape==(20,2),"expected one robot cell")
            b._strict_order=np.argsort(b.slot[:,1])
            require(np.array_equal(b.slot[b._strict_order,1],np.arange(20)),"wrong driver layout")
            b._strict_indices=np.ascontiguousarray(b.order[pad_start:pad_start+4],dtype=np.uint32)
            b._strict_targets=np.zeros((len(b.order),7),dtype=np.float32)
            b._strict_targets[:,6]=1
        logs.append(b.driver.get_transforms()[b._strict_order].copy())
    def step(b,targets):
        if not logs:capture(b)
        require(expected is not None and len(logs)<len(expected) and np.array_equal(targets[0],expected[len(logs)]),
                "unexpected robot step")
        # The index list selects only four kinematic finger bodies. The rest
        # of this view consists of free simulation bodies and is never written.
        b._strict_targets[b._strict_indices]=targets[0,:4]
        b.body.set_kinematic_targets(b._strict_targets,b._strict_indices)
        old_step(b,targets)
        capture(b)
    with ExitStack() as stack:
        environment.apply_floor(stack,engine_module,out)
        stack.enter_context(patch.object(engine_module.Shape,"wrist",wrist))
        stack.enter_context(patch.object(batch,"step",step))
        for module in (engine_module,physical_module):
            if hasattr(module,"path"):
                stack.enter_context(patch.object(module,"path",locked_path))
        # Reset clips to limits in the legacy task. A clipped initial state is
        # never silently accepted in a measured-state trial.
        if hasattr(engine_module,"World"):
            original=engine_module.World.reset
            def reset(world,layout,q0,*args,**kwargs):
                require(np.array_equal(q0,q[0]),"reset did not use the first sample")
                result=original(world,layout,q0,*args,**kwargs)
                require(np.array_equal(world.q,q[0]),"reset clipped the initial state")
                return result
            stack.enter_context(patch.object(engine_module.World,"reset",reset))
        yield
    require(expected is not None and len(logs)==len(expected),"wrong count of live PhysX observations")
    np.savez_compressed(Path(out)/"robot.npz",kinematic=np.stack(logs),episode=np.int64(ep),
                        hz=np.int64(30*substeps),obs_sha256=np.array(sha(obs_path)))


def delta(a,b):
    """Compare XYZW transforms, respecting quaternion sign ambiguity."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    require(a.shape==b.shape and a.ndim==3 and a.shape[-1]==7 and
            np.isfinite(a).all() and np.isfinite(b).all(),"invalid transforms")
    pos=float(1000*np.linalg.norm(a[...,:3]-b[...,:3],axis=-1).max())
    x,y=a[...,3:],b[...,3:]
    for z in (x,y):
        require(np.allclose(np.linalg.norm(z,axis=-1),1,atol=1e-5,rtol=0),"non-unit quaternion")
    x=x/np.linalg.norm(x,axis=-1,keepdims=True)
    y=y/np.linalg.norm(y,axis=-1,keepdims=True)
    dist=np.minimum(np.linalg.norm(x-y,axis=-1),np.linalg.norm(x+y,axis=-1)).max()
    angle=float(np.rad2deg(4*np.arcsin(min(1.,dist/2))))
    require(pos<=RULES["max_position_error_mm"] and angle<=RULES["max_rotation_error_deg"],
            f"PhysX body mismatch {pos:.7g} mm, {angle:.7g} deg")
    return pos,angle


def topology(task,path):
    from pxr import Usd,UsdPhysics as P
    stage=Usd.Stage.Open(str(path))
    root="/World/E000/"
    a=FINGERS[task]
    expected={f"D{i:02d}":a<=i<a+4 for i in range(BODIES[task])}
    expected.update({f"K{i:02d}":True for i in range(20)})
    bodies={p.GetName():p for p in stage.GetPrimAtPath(root[:-1]).GetChildren() if p.HasAPI(P.RigidBodyAPI)}
    require(bodies.keys()==expected.keys(),"unexpected body inventory")
    for name,is_kin in expected.items():
        p=bodies[name]
        api=P.RigidBodyAPI(p)
        require(bool(api.GetRigidBodyEnabledAttr().Get()) and bool(api.GetKinematicEnabledAttr().Get())==is_kin,
                "robot/object mobility mismatch "+name)
        require(not any(at.GetNumTimeSamples() for at in p.GetAttributes() if at.GetName().startswith("xformOp:")),
                "animated construction transform "+name)
        if name.startswith("D") or int(name[1:])>=4:
            require(any(c.HasAPI(P.CollisionAPI) and P.CollisionAPI(c).GetCollisionEnabledAttr().Get()
                        for c in p.GetChildren()),"missing collider "+name)
    joints=[p for p in stage.Traverse() if p.IsA(P.Joint)]
    require(len(joints)=={17:3,39:24,5:0}[task],"unexpected joint count")
    for joint in joints:
        targets=[str(t).removeprefix(root) for k in range(2)
                 for t in joint.GetRelationship("physics:body"+str(k)).GetTargets()]
        require(len(targets)==2 and all(expected.get(k) is False for k in targets),
                "joint connects to a robot or the world")
    return len(expected)-24


def initial(task,layout,p):
    from scipy.spatial.transform import Rotation
    ix={17:[0,1,2,10,11],39:list(range(11)),5:[0,1,2]}[task]
    ref=np.asarray(layout,float)
    require(ref.shape==(len(ix),4),"unregistered initial object transforms")
    pos=np.linalg.norm(p[0,ix,:3].astype(float)*1000-ref[:,:3],axis=1)
    rot=Rotation.from_quat(p[0,ix,3:])*Rotation.from_euler("z",ref[:,3],degrees=True).inv()
    deg=np.rad2deg(rot.magnitude())
    return dict(verified=True,independent=False,position_max_mm=float(pos.max()),rotation_max_deg=float(deg.max()),
                bodies=ix,position_mm=pos.tolist(),rotation_deg=deg.tolist(),
                source="Post-settle PhysX vs registered object layout. Same initialization source, not independent ground truth.")


def trace(task,ep,out,obs_path,par,layout):
    q=source(obs_path)
    n=len(q)
    sub=STEPS[task]
    size=(n-1)*sub+1
    sig=sha(obs_path)
    start=FINGERS[task]
    count=topology(task,out/"construction.usdc")
    with np.load(out/"states.npz",allow_pickle=False) as s, np.load(out/"substeps.npz",allow_pickle=False) as z, \
         np.load(out/"robot.npz",allow_pickle=False) as log:
        check_commands(q,s["q"][0],s["commands"])
        require(np.array_equal(s["q"],q),"executed arm or gripper changed")
        require(int(log["hz"])==sub*30 and int(log["episode"])==ep and str(log["obs_sha256"])==sig,
                "robot receipt identity changed")
        for values,length,hz in [(s["t"],n,30),(z["t"],size,30*sub)]:
            require(values.shape==(length,) and np.allclose(values,np.arange(length)/hz,atol=1e-7,rtol=0),
                    "timebase changed")
        p=z["pose"]
        require(p.shape==(size,BODIES[task],7) and np.isfinite(p).all() and np.array_equal(p[::sub],s["pose"]),
                "missing, extended or inconsistent physics states")
        tips,expected=kinematics(q,sub,par["offset"])
        tcp=s["tcp"]
        require(tcp.shape==tips.shape and np.allclose(tips,tcp,atol=1e-9,rtol=0),"FK changed")
        driver_mm,driver_deg=delta(log["kinematic"],expected)
        pad_mm,pad_deg=delta(p[:,start:start+4],expected[:,:4])
        tcp_mm=float(np.linalg.norm(tips[:,:,:3,3]-tcp[:,:,:3,3],axis=2).max()*1000)
        return (dict(verified=True,source="observation.state",episode=ep,obs_sha256=sig,
                     commands_sha256=signature(q[1:]),state_sha256=signature(q),frames=n,substeps=size-1,hz=30*sub,
                     dynamic_object_bodies=count,max_joint_error_rad=0.,max_grip_error=0.,
                     max_tcp_error_mm=tcp_mm,max_driver_error_mm=driver_mm,max_pad_error_mm=pad_mm,
                     max_rotation_deg=max(driver_deg,pad_deg),hold_frames=0,interpolation="linear joint space"),
                initial(task,layout,p))


def measure(task,mod,ep,out,model):
    data=mod.measure(ep,out,model)
    info=mod.case(ep)
    require(info["stream"]=="strict-state","wrong motion stream")
    cfg=load(out/("recipe.json" if task==39 else "config.json"))
    if task==39:mod.setup()
    if task==17:mod.setup(ep)
    with (mod._modules() if task==5 else nullcontext()):
        proof,start=trace(task,ep,out,info["obs"],cfg["params"],cfg["initial" if task==39 else "layout"])
    require(data["command_sha256"]==proof["commands_sha256"],"motion hash disagrees with observation adapter")
    from .materials import readback
    data["data"]["physical"]=readback(task,out/"construction.usdc",model)
    data.update(strict=proof,initial=start,registration=environment.readback(task,ep,out,model))
    return plain(data)
