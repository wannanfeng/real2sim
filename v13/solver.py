"""Controlled changes to PhysX iteration counts and independent, finer-step replay.

A solver probe reopens the original construction on an anonymous layer. It
cannot publish a candidate, write to the run, or provide a robot trajectory.
All FK targets are recomputed at the new clock from the source joint samples.
"""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import plain,sha,load,write
from v11 import strict
from v12.tracking import groups,names

ROOT="/World/E000/"
FREQ="physxScene:timeStepsPerSecond"
ITERS=("physxRigidBody:solverPositionIterationCount","physxRigidBody:solverVelocityIterationCount")
BASE={17:[32,4],39:[32,4],5:[48,6]}
LIMITS=dict(position_p95_mm=4.,position_peak_mm=12.,angle_p95_deg=5.,angle_peak_deg=15.,
            gravity_error_mm=4.,terminal_speed_mm_s=50.)
def require(ok,why):
    if not ok:raise ValueError(why)


def validate(task,x):
    require(task in BASE and type(x) is dict and set(x)<= {"iteration_factor"},"Invalid solver fields")
    factor=x.get("iteration_factor",1)
    require(type(factor) is int and factor in (1,2,3),"Unsupported solver iterations")
    return [i*factor for i in BASE[task]]


@contextmanager
def apply(task,settings):
    desired=validate(task,settings)
    if desired==BASE[task]:
        yield
        return
    original=strict.motion
    @contextmanager
    def scoped(ep,out,obs,physical,engine,pad,sub):
        init=engine.Shape.__init__
        def configure(shape,*args,**kw):
            init(shape,*args,**kw)
            for i in range(strict.BODIES[task]):
                p=shape.st.GetPrimAtPath(shape.prefix+f"D{i:02d}")
                for tag,value in zip(ITERS,desired,strict=True):p.GetAttribute(tag).Set(value)
        with patch.object(engine.Shape,"__init__",configure),original(ep,out,obs,physical,engine,pad,sub):
            yield
    with patch.object(strict,"motion",scoped):yield


def readback(task,run,settings):
    from pxr import Usd
    st=Usd.Stage.Open(str(run/"construction.usdc"))
    wanted=validate(task,settings)
    scene=st.GetPrimAtPath("/World/Physics")
    hz=scene.GetAttribute(FREQ).Get()
    require(hz==30*strict.STEPS[task] and scene.GetAttribute("physxScene:solverType").Get()=="TGS","Changed solver or rate")
    for i in range(strict.BODIES[task]):
        b=st.GetPrimAtPath(ROOT+f"D{i:02d}")
        require([b.GetAttribute(k).Get() for k in ITERS]==wanted,"Wrong solver budget")
    return dict(hz=hz,iterations=wanted,solver="TGS")


def target_sequence(task,mod,ep,run,sub):
    info=mod.case(ep)
    q=strict.source(info["obs"])
    par=load(run/("recipe.json" if task==39 else "config.json"))["params"]
    if task==39:mod.setup()
    if task==17:mod.setup(ep)
    require(sub in (8,16,32,64),"Invalid integration clock")
    with (mod._modules() if task==5 else nullcontext()):
        from arm21 import forward,encode
        # Interpolate joint space, with no smoothing or Cartesian fitting.
        idx=np.arange((len(q)-1)*sub+1)
        f,r=np.divmod(idx,sub)
        u=q[f]*(1-r[:,None]/sub)+q[np.minimum(f+1,len(q)-1)]*(r[:,None]/sub)
        require(np.array_equal(u[::sub],q),"Changed recorded sample")
        return np.concatenate([encode(forward(u[i:i+512],par["offset"])[1]) for i in range(0,len(u),512)])


def bind(st,hz,task,mode):
    from pxr import Gf,UsdPhysics as P
    st.GetPrimAtPath("/World/Physics").GetAttribute(FREQ).Set(hz)
    if mode=="replay":return
    # Diagnostic fixtures isolate each multipart asset on the same support.
    # Robot bodies remain fixed and have no fixture collisions. No diagnostic
    # transforms or velocities enter a demonstration.
    items=groups(task)
    peers={i:name for name in names(task) for i in items[name]}
    for i,name in peers.items():
        p=st.GetPrimAtPath(ROOT+f"D{i:02d}")
        old=p.GetAttribute("xformOp:translate").Get()
        if mode=="drop" or mode=="bend":
            dz=.05 if mode=="drop" else .22
            p.GetAttribute("xformOp:translate").Set(old+Gf.Vec3d(0,0,dz))
        if mode=="slide":
            P.RigidBodyAPI(p).CreateVelocityAttr(Gf.Vec3f(.2,0.,0.))
        if mode=="bend" and i in (5,6,7):P.RigidBodyAPI(p).CreateKinematicEnabledAttr(True)
        rel=P.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel()
        banned=[ROOT+f"D{j:02d}" for j in range(strict.BODIES[task]) if peers.get(j)!=name]
        banned.extend(ROOT+f"K{j:02d}" for j in range(20))
        rel.SetTargets(sorted(set(map(str,rel.GetTargets()))|set(banned)))


def integrate(task,run,hz,mode,targets=None):
    from pxr import Usd,UsdUtils
    import omni.physx
    import omni.physics.tensors as tensors
    st=Usd.Stage.Open(str(run/"construction.usdc"))
    st.SetEditTarget(st.GetSessionLayer())
    bind(st,hz,task,mode)
    cache=UsdUtils.StageCache.Get()
    sid=cache.Insert(st)
    sim=omni.physx.get_physx_simulation_interface()
    sim.attach_stage(sid.ToLongInt())
    driver=body=sv=None
    try:
        def step(k):
            sim.simulate(1./hz,k/hz)
            sim.fetch_results()
        def order(view):
            return np.asarray([int(n.split("/")[-1][1:]) for n in view.prim_paths]).argsort()
        step(1)
        sv=tensors.create_simulation_view("numpy",sid.ToLongInt())
        body=sv.create_rigid_body_view("/World/E*/D*")
        ix=order(body)
        require(len(ix)==strict.BODIES[task],"Incomplete test scene")
        if mode!="replay":
            x=[body.get_transforms()[ix]]
            for k in range(2,hz+1):
                step(k)
                x.append(body.get_transforms()[ix])
            return dict(pose=np.asarray(x),hz=hz)
        driver=sv.create_rigid_body_view("/World/E*/K*")
        jx=order(driver)
        require(len(jx)==20,"Incomplete solver probe")
        pad=strict.FINGERS[task]
        subset=np.ascontiguousarray(ix[pad:pad+4],np.uint32)
        indices=np.arange(20,dtype=np.uint32)
        pads=np.zeros((len(ix),7),np.float32)
        pads[:,6]=1.
        for k in range(2,hz//4+1):step(k)
        pose=np.empty((len(targets),len(ix),7),np.float32)
        live=np.empty_like(targets)
        for k,t in enumerate(targets):
            if k:
                pads[subset]=t[:4]
                body.set_kinematic_targets(pads,subset)
                driver.set_kinematic_targets(np.ascontiguousarray(t[np.argsort(jx)],dtype=np.float32),indices)
                step(k+hz//4)
            pose[k]=body.get_transforms()[ix]
            live[k]=driver.get_transforms()[jx]
        return dict(pose=pose,hz=hz,kinematic=live)
    finally:
        driver=body=sv=None
        sim.detach_stage()
        cache.Erase(sid)


def fixture_report(task,folder):
    data={}
    for name in names(task):data[name]={}
    for mode in ("drop","slide")+(("bend",) if task==39 else ()):
        with np.load(folder/(mode+".npz"),allow_pickle=False) as z:
            xs,hz=z["pose"].astype(float),int(z["hz"])
        require(hz==strict.STEPS[task]*30 and xs.shape==(hz,strict.BODIES[task],7) and np.isfinite(xs).all(),"Invalid fixture trace")
        for name in names(task):
            ids=groups(task)[name]
            root=xs[:,ids[0],:3]*1000
            rec=data[name]
            if mode=="drop":
                k=round(.055*hz)
                fall=root[0,2]-root[k,2]
                expected=4905*((k+1)*(k+2)-2)/hz**2
                rec["fall_mm"]=fall
                rec["gravity_error_mm"]=abs(fall-expected)
                rec["terminal_speed_mm_s"]=np.linalg.norm(root[-1]-root[-1-hz//10])*10
                rec["bounce_after_impact_mm"]=max(0.,float(root[int(.115*hz):,2].max()-root[-1,2]))
            if mode=="slide":
                rec["slide_mm"]=np.linalg.norm(root[-1,:2]-root[0,:2])
                rec["end_slide_speed_mm_s"]=np.linalg.norm(root[-1]-root[-1-hz//10])*10
            if mode=="bend" and name.endswith("watch"):
                tips=xs[:,[ids[5],ids[8]],:3]*1000
                rec["bend_tip_drop_mm"]=(tips[0,:,2]-tips[-1,:,2]).tolist()
                rec["end_tip_span_mm"]=np.linalg.norm(tips[-1,0]-tips[-1,1])
    for rec in data.values():
        rec["status"]="pass" if rec["gravity_error_mm"]<=LIMITS["gravity_error_mm"] and max(
            rec["terminal_speed_mm_s"],rec["end_slide_speed_mm_s"])<=LIMITS["terminal_speed_mm_s"] else "fail"
    return plain(dict(status="pass" if all(r["status"]=="pass" for r in data.values()) else "fail",
        objects=data,note="Isolated fixtures. Drop and settling guards only. Slide distance and gravity drape are sensitivity observations, not measured real-world targets."))


def difference(task,x,y):
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),"Unmatched convergence grids")
    rows={}
    for obj in names(task):
        ids=groups(task)[obj]
        a,b=x[:,ids],y[:,ids]
        d=1000*np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1)
        ang=np.degrees((Rotation.from_quat(a[:,:,3:].reshape(-1,4))*Rotation.from_quat(
            b[:,:,3:].reshape(-1,4)).inv()).magnitude()).reshape(d.shape)
        v=dict(position_p95_mm=np.percentile(d,95),position_peak_mm=d.max(),angle_p95_deg=np.percentile(ang,95),angle_peak_deg=ang.max())
        v["status"]="pass" if all(v[k]<=LIMITS[k] for k in v) else "fail"
        rows[obj]=v
    return plain(dict(objects=rows,status="pass" if all(r["status"]=="pass" for r in rows.values()) else "fail"))


def audit_probes(task,mod,ep,run,folder,factors):
    validate_factors(factors)
    hz=strict.STEPS[task]*30
    base=sha(run/"construction.usdc")
    with np.load(run/"substeps.npz",allow_pickle=False) as z:ref=z["pose"].astype(float)
    responses=[]
    pad=strict.FINGERS[task]
    prior_factor=1
    for factor in [1,*factors]:
        with np.load(folder/f"x{factor}.npz",allow_pickle=False) as z:
            require(int(z["hz"])==hz*factor,"Solver probe clock")
            xs=z["pose"].astype(float)
            tgt=target_sequence(task,mod,ep,run,hz*factor//30)
            fk=strict.delta(z["kinematic"],tgt)
            tips=strict.delta(xs[:,pad:pad+4],tgt[:,:4])
            item=difference(task,ref,xs[::(factor//prior_factor)])
            item.update(hz=hz*factor,reference_hz=hz*prior_factor,driver_mm_deg=fk,pad_mm_deg=tips)
            responses.append(item)
            ref,prior_factor=xs,factor
    units=fixture_report(task,folder)
    control=responses.pop(0)
    stable=control["status"]=="pass"
    ok=units["status"]=="pass" and stable and all(x["status"]=="pass" for x in responses)
    return plain(dict(construction=base,status="pass" if ok else ("fail" if stable or units["status"]=="fail" else "unknown"),same_clock=control,fixtures=units,convergence=responses,limits=LIMITS,
                      note="Independent integrations of the same construction. Scores cannot select a preferred timestep."))


def validate_factors(factors):
    require(type(factors) is list and all(type(x) is int for x in factors) and factors in ([2],[2,4]),"Use 2x or 2x and 4x probes")


def run_probes(task,mod,ep,run,folder,factors):
    validate_factors(factors)
    folder.mkdir(parents=True,exist_ok=False)
    hz=strict.STEPS[task]*30
    for mode in ("drop","slide")+(("bend",) if task==39 else ()):
        np.savez_compressed(folder/(mode+".npz"),**integrate(task,run,hz,mode))
    for factor in [1,*factors]:
        targets=target_sequence(task,mod,ep,run,hz*factor//30)
        np.savez_compressed(folder/f"x{factor}.npz",**integrate(task,run,hz*factor,"replay",targets))
    write(folder/"probe.json",audit_probes(task,mod,ep,run,folder,factors))
