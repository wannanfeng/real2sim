"""Task 05/99. Recorded follower motion, 480 Hz physics and optical diagnostics."""
from contextlib import contextmanager
import hashlib

import math
import os
from pathlib import Path
import sys

import numpy as np
from . import environment

from experiments.io import ROOT, load, sha, plain
from experiments.protocols import base, rule

HOME = Path(os.getenv("R2S_HANG_ROOT", ROOT/"projects/05")).resolve()
CORE = HOME/"scripts/mugs"
DATA = HOME/"data"
SHA = "9506ba2374cf002d9eeda8917bd5e62951252dc963ebd02803f28464e63fa72a"
NAMES = ["rack", "white_mug", "pink_mug"]
SUB = 16
STAGES = (
    ("rack_approach", 0, 109, 0), ("rack_grasp", 110, 145, 0),
    ("rack_carry", 146, 226, 0), ("rack_place", 227, 390, 0),
    ("white_grasp", 391, 440, 1), ("white_carry", 441, 529, 1),
    ("white_thread", 530, 573, 1), ("white_release", 574, 650, 1),
    ("pink_grasp", 651, 744, 2), ("pink_carry", 745, 843, 2),
    ("pink_thread", 844, 912, 2), ("pink_release", 913, 983, 2))
PARAMS = dict(
    rack_mass=(.110, .300, "kg", "rack", "SDK mesh estimate 311.803 cm3 times assumed wood density 650 kg/m3"),
    mug_mass=(.030, .070, "kg", "white_mug", "Both cups share SDK shell volume 42.043 cm3 times assumed density 1100 kg/m3"),
    rack_mu=(.20, .95, "1", "rack", "Weak engineering range for the rack material. Pair friction differs."),
    mug_mu=(.20, .95, "1", "white_mug", "Shared cup material. Applies to both white_mug and pink_mug."),
    table_mu=(.20, .95, "1", "rack", "Supporting table material, estimated. Rack-table static friction is the product."))


def _check(ep):
    if ep != 99:
        raise ValueError("Only Task 05 episode 99 is registered")
    if sha(DATA/"manifest.json") != SHA:
        raise ValueError("Source manifest changed")
    manifest = load(DATA/"manifest.json")
    for name, expected in manifest.items():
        if sha(HOME/name) != expected:
            raise ValueError("Source fingerprint mismatch "+name)
    return [HOME/name for name in manifest]


def case(ep):
    sources = _check(ep)
    par = load(CORE/"world.json")
    windows = [dict(id=name, start=a, end=b, arm="left" if obj == 1 else "right", object=NAMES[obj])
               for name, a, b, obj in STAGES]
    return dict(task=5, episode=ep, stream="strict-state", obs=str(DATA/"obs.npz"), windows=windows,
        parameters={k:dict(default=par[k],lo=a,hi=b,unit=u,object=obj,source=s)
                    for k,(a,b,u,obj,s) in PARAMS.items()},
        files=sorted(str(f) for f in set(sources + [DATA/"manifest.json"] + list(CORE.glob("*.py")))),
        fixed=dict(physics_hz=480, source_frames=984, extra_hold_frames=0, peg_white=1, peg_pink=5,
                   action_source="All 14 measured follower channels. Kinematic arms and fingers.",
                   ownership="The two mugs have tied mass and friction. A free rigid rack includes its base and six pegs.",
                   combination="Product below unity for both materials. Otherwise maximum. Dynamic friction is 0.83 static.",
                   objects=NAMES, layout=load(CORE/"layout.json"), **{k:v for k,v in par.items() if k not in PARAMS}))


def _params(model):
    if set(model)!=set(PARAMS):
        raise ValueError("Expected only all five shared Task 05 scalars")
    if not all(type(x) in (float,int) and math.isfinite(x) and PARAMS[k][0]<=x<=PARAMS[k][1]
               for k,x in model.items()):
        raise ValueError("Task 05 physical coefficient outside its registered interval")
    return dict(load(CORE/"world.json"),**model)


@contextmanager
def _modules():
    # The existing Isaac task uses absolute imports also used by other adapters.
    keys={p.stem for p in CORE.glob("*.py")}
    old={k:sys.modules.pop(k) for k in keys if k in sys.modules}
    sys.path.insert(0,str(CORE))
    try:
        yield
    finally:
        sys.path.remove(str(CORE))
        for k in keys:
            sys.modules.pop(k,None)
        sys.modules.update(old)


def solve(ep,out,model):
    from . import strict
    _check(ep)
    _params(model)
    out=Path(out).resolve()
    with _modules():
        import solve as physical_module
        import world as engine_module
        from unittest.mock import patch
        configured=environment.layout(5,ep,out)
        base_load=physical_module.load
        def read(path):
            if Path(path).name=="layout.json":return configured
            return base_load(path)
        with strict.motion(ep,out,DATA/"obs.npz",physical_module,engine_module,3,SUB), patch.object(physical_module,"load",read):
            physical_module.solve(out,"measured",[],last=983,extend=0,audit=True,overrides=model)


def export_visual(ep,out):
    _check(ep)
    with _modules():
        from make_scene import export
        export(Path(out))


def _delta(x):
    d=x-x[:4].mean(axis=0)
    return d[-10:].mean(axis=0),np.linalg.norm(d,axis=1).max()


def _optical(p):
    """Use pre-registered RGB crops on the original clock. No fitting to the simulated video."""
    from common import matrices,mesh
    from drift_review import moving_camera
    from photo import project
    from compare_review import act,observations
    from metrics_review import ph
    measured=observations()
    m=matrices(p[:,:3])
    yaw=np.rad2deg(np.unwrap(np.arctan2(m[:,0,1,0],m[:,0,0,0])))
    yaw-=360*np.round((np.median(yaw[500:530])-np.median(measured[500:530,0]))/360)
    white=project(p[:,1,:3]*1000)[:,1]
    white-=np.median(white[710:760])
    sim=act(np.c_[yaw,yaw-np.median(yaw[500:530]),white])
    # Fixed-window argmax returns a frame even for a stationary or falling cup.
    # Require the existing peak detector to witness a peak in that window.
    sim["peak_observed"]=[bool(np.any((sim["prominent_peaks"]>=a)&(sim["prominent_peaks"]<=b)))
                          for a,b,_,_ in ph[:3]]
    real=act(measured)
    with np.load(DATA/"optical.npz",allow_pickle=False) as z:
        real_disk=z["center"][24:75,:2]
    proj,_,_=moving_camera()
    v,_,_,comp=mesh(0)
    h=v[comp==0,2].max()
    disk=proj((1000*p[:,0,:3]+m[:,0]@[0,0,h])[529:580])
    dr,peak_r=_delta(real_disk)
    ds,peak_s=_delta(disk)
    # Late pink settling uses the dark inner rim of the real cup and simulated rim center.
    roi=np.load(DATA/"pink_roi.npy",allow_pickle=False).astype(float)
    y,x=np.mgrid[192:225,265:303]
    weight=np.clip((113-roi[:,:,:,1])/35,0,1)
    pink=np.column_stack([(weight*k).sum((1,2))/weight.sum((1,2)) for k in (x,y)])
    pr=project((1000*p[:,2,:3]+m[:,2]@[0,0,95])[955:984])
    return dict(real=real,sim=sim,disk_reference_px=dr,disk_simulated_px=ds,
                disk_error_px=float(np.linalg.norm(dr-ds)),real_excursion_px=peak_r,sim_excursion_px=peak_s,
                white_rmse_px=np.mean((measured[580:700,2]-white[580:700])**2)**.5,
                pink_reference_px=np.ptp(pink,0),pink_simulated_px=np.ptp(pr,0),
                rack_yaw_345=float(yaw[345]),rack_yaw_real_345=float(measured[345,0]))


def _probes(opt):
    """Continuous measurements and predeclared guards, including the known disk mismatch."""
    probes=[]
    def add(key,stage,obj,v,t,tol,unit,src,kind="abs",required=True,origin="proxy"):
        probes.append(dict(id=key,stage=stage,object=NAMES[obj],kind=kind,value=v,target=t,tol=tol,unit=unit,
                           source=src,origin=origin,required=required))
    real,s=opt["real"],opt["sim"]
    yaw="Observed overhead peg angle, checked against the right wrist wood grain"
    rim="Relative projected white foot versus overhead spot. Photometric proxy."
    disk="Right-wrist disk center from RGB versus projected base top, frames 529-579"
    for q in ("turn_deg","recovery_deg"):
        # Express the simulation in the reference angle branch.
        v=real[q]+(s[q]-real[q]+180)%360-180
        add("rack_"+q,"white_thread" if q=="turn_deg" else "white_release",0,v,real[q],5,"deg",yaw)
    add("rack_onset","white_thread",0,s["first_gt2"],real["first_gt2"],4,"frame",yaw)
    add("disk_center","white_thread",0,opt["disk_error_px"],0.,4.,"px",disk)
    add("disk_excursion","white_thread",0,opt["sim_excursion_px"],opt["real_excursion_px"],4.,"px",disk)
    for j in range(3):
        peak=int(s["peaks"][j]) if s["peak_observed"][j] else None
        add("swing_peak_"+str(j+1),"white_release",1,peak,int(real["peaks"][j]),4.,"frame",rim)
        a=real["span_px"][j]
        add("swing_span_"+str(j+1),"white_release",1,s["span_px"][j],a,max(4.,.30*a),"px",rim)
    add("swing_cycles","white_release",1,len(s["prominent_peaks"]),3,1,"count",rim,kind="min")
    add("swing_projection_rmse","white_release",1,opt["white_rmse_px"],0.,4.,"px",rim,required=False)
    add("white_rest","white_release",1,s["residual_px"],3.,2.,"px",rim+" F710-759",kind="max")
    for j,axis in enumerate("uv"):
        add("pink_rest_"+axis,"pink_release",2,opt["pink_simulated_px"][j],3.,2.,"px",
            "F955-983 overhead pink inner rim span compared with a 3 px visibility limit",kind="max")
    return plain(probes)


def _readout(out,par):
    from common import matrices
    from evaluate import minheight
    from threading05 import threading
    cfg=load(out/"config.json")
    if (cfg["params"]!=par or cfg["layout"]!=environment.layout(5,99,out) or cfg["adapter"]!=[] or
            cfg["mode"]!="measured" or cfg["episode_frames"]!=984 or cfg["extension"]!=0 or cfg["substeps"]!=SUB):
        raise ValueError("Unexpected motion, world, layout or clock")
    with np.load(DATA/"obs.npz",allow_pickle=False) as source:
        q=source["q"]
    with np.load(out/"states.npz",allow_pickle=False) as z,np.load(out/"substeps.npz",allow_pickle=False) as sub:
        p,imp,pts=sub["pose"],sub["imp"],sub["points"]
        u=z["commands"]
        n=983*SUB+1
        if (p.shape!=(n,7,7) or imp.shape!=(n,9,9) or pts.ndim!=2 or pts.shape[1]!=8 or
            q.shape!=(984,14) or not np.array_equal(z["q"],q) or not np.array_equal(u,q[1:]) or
            not np.isfinite(p).all() or not np.isfinite(imp).all() or not np.isfinite(pts).all() or
            np.any(imp<0) or not np.allclose(np.linalg.norm(p[:,:,3:],axis=2),1,rtol=0,atol=1e-5)
            or not np.array_equal(p[::SUB],z["pose"]) or not np.allclose(sub["t"],np.arange(len(p))/480.,rtol=0,atol=1e-7)):
            raise ValueError("Invalid 480 Hz trace or changed follower samples")
    opt=_optical(p[::SUB])
    probes=_probes(opt)
    geo=load(out/"geometry.json")
    masses=[par['rack_mass'],par['mug_mass'],par['mug_mass']]+[.034]*4
    cooked=load(out/"cooked.json")
    expected_hulls=set(f"D00_{n}" for n in ["base","post",*(f"peg_{i}" for i in range(1,7))])
    for i in (1,2):
        expected_hulls.add(f"D{i:02d}_foot")
        expected_hulls.update(f"D{i:02d}_wall_{j}_{n}" for j,num in enumerate((24,48)) for n in range(num))
        expected_hulls.update(f"D{i:02d}_handle_{n}" for n in range(12))
    support=geo["support_nInput_nCooked_min_max_mm"]
    ok_geo=(geo["parts"]==len(cooked)==222 and expected_hulls<=set(cooked)==set(support)
            and all(len(cooked[name])==v[1]>=4 and v[2]>=-2.0 and v[3]<=.05 for name,v in support.items()))
    spec=base("05-99")
    spec.update(frames=984,assets=[rule("registered_mass",True,gate=True),rule("cooked_shapes",True,gate=True)])
    v=dict(registered_mass=bool(np.allclose(np.array(geo["mass"]).reshape(-1),masses,atol=1e-7,rtol=0)),
           cooked_shapes=bool(ok_geo))
    events={}
    rot=matrices(p[:,:3])
    clear=np.array([minheight(p,rot,i) for i in range(3)]).T-environment.height(out)
    tilt=np.rad2deg(np.arccos(rot[:,:,2,2].clip(-1,1)))
    drift=np.linalg.norm(p[:,:3,:2]-p[:1,:3,:2],axis=2)*1000
    evidence="Task 05/99 annotated visual and gripper windows. Exact contact clock unavailable."
    def guard(key,x,limit,tol):
        spec["protection"].append(rule(key,limit,kind="max",tol=tol,require=True))
        v[key]=float(x)
    guard("rack_tilt_deg",tilt[245*SUB:983*SUB+1,0].max(),8.,8.)
    for i,stop in enumerate([109,390,650]):
        guard(NAMES[i]+"_initial_drift_mm",drift[:stop*SUB+1,i].max(),10.,10.)
        guard(NAMES[i]+"_initial_tilt_deg",tilt[:stop*SUB+1,i].max(),8.,8.)
    def test(name,tokens,matched,passed):
        start,end=next((a,b) for k,a,b,_ in STAGES if k==name)
        # Midpoints encode interval presence only, never a measured onset.
        center=(start+end)/2
        spec["stages"].append(dict(id=name,window=[start,end],tol_frames=0,
             source=evidence+" Midpoint labels encode presence only.",
             events=[[t,center] for t in tokens],response=[rule(name+"_valid",True,evidence,require=True)]))
        v[name+"_valid"]=bool(passed)
        events[name]=[[t,center] for t in matched]
    def interval(a,b):
        return slice((a-1)*SUB+1,b*SUB+1)
    def pinch(a,b):
        x=held[interval(a,b)]
        return x.reshape(-1,SUB).any(axis=1).all(),float(x.mean())
    diagnostics={}
    pairs=np.array([part[0] for part in cfg["parts"]])[pts[:,1:3].astype(int)]
    labels=np.array([part[1] for part in cfg["parts"]])[pts[:,1:3].astype(int)]
    rack_part=np.where(pairs[:,0]==0,labels[:,0],labels[:,1])
    other=np.where(pairs[:,0]==0,labels[:,1],labels[:,0])
    for i,(lo,hi,pad) in enumerate([(123,140,5),(426,440,3),(735,744,5)]):
        obj=NAMES[i]
        prefix=["rack","white","pink"][i]
        held=(imp[:,i,pad:pad+2]>1e-7).all(1)
        pad_any=(imp[:,i,3:7]>1e-7).any(1)
        contact=NAMES[i]+"_bilateral"
        key=prefix+"_grasp"
        good,ratio=pinch(lo,hi)
        test(key,[contact],[contact] if good else [],clear[hi*SUB,i]>10)
        probes.append(dict(id=prefix+"_pinch_fraction",stage=key,object=obj,kind="min",value=ratio,
            target=.85,tol=.15,unit="1",source=f"Simultaneous bilateral contact fraction over frames {lo}-{hi}",
            origin="guard",required=True))
        release=np.flatnonzero(pad_any)
        diagnostics[obj]=dict(bilateral_fraction=ratio,final_pad_frame=float(release[-1]/SUB) if len(release) else None,
                              max_lift_mm=float(clear[:,i].max()),end_xyz_mm=p[983*SUB,i,:3]*1000)
        if i==0:
            test("rack_approach",[],["unwanted"] if pad_any[:109*SUB+1].any() else [],drift[:109*SUB+1,0].max()<=10)
            ok,_=pinch(146,210)
            test("rack_carry",[contact],[contact] if ok else [],clear[180*SUB,0]>20 and clear[226*SUB,0]<=20)
            err=np.linalg.norm(p[345*SUB,0,:2]*1000-[588.,312.])
            placed=abs((opt["rack_yaw_345"]-190+180)%360-180)<=10 and err<=20
            test("rack_place",[],["rack_touch"] if pad_any[245*SUB:391*SUB].any() else [],placed)
            guard("rack_after_release_contacts",int(pad_any[245*SUB:].any()),0,1.)
            diagnostics[obj].update(center_error_mm=err,onset_observed=opt["sim"]["first_gt2"] is not None,
                disk_shift_real_px=opt["disk_reference_px"],
                disk_shift_sim_px=opt["disk_simulated_px"],yaw_real_deg=opt["real"]["turn_deg"],yaw_sim_deg=opt["sim"]["turn_deg"])
            continue
        a,b,through,since,peg=[(441,529,573,650,1),(745,843,897,949,5)][i-1]
        field=threading(p,i)
        inside=field["threaded"][:,peg-1]
        mask=(pairs.min(axis=1)==0)&(pairs.max(axis=1)==i)
        foot=np.zeros(len(p),bool)
        foot[pts[mask&(rack_part=="base"),0].astype(int)]=True
        hp=pts[mask&(rack_part==f"peg_{peg}")&np.char.startswith(other,"handle")]
        hits=np.zeros(len(p),bool)
        hits[hp[:,0].astype(int)]=True
        # Sleeping reports disappear. Require a handle contact since the latest peg entry.
        ix=np.arange(len(p))
        witness=np.maximum.accumulate(np.where(hits,ix,-1))>np.maximum.accumulate(np.where(~inside,ix,-1))
        supported=inside&witness&~foot&~(imp[:,i,3:]>1e-7).any(1)&(clear[:,i]>0)
        ok,ratio=pinch(a,b)
        test(prefix+"_carry",[contact],[contact] if ok else [],clear[interval(a,b),i].min()>10)
        t0,t1=((530,573) if i==1 else (844,912))
        ok,_=pinch(t0,t1)
        test(prefix+"_thread",[contact],[contact] if ok else [],
             inside[through*SUB:(through if i==1 else 907)*SUB+1].all() and clear[interval(t0,t1),i].min()>10)
        peg_name=f"{prefix}_handle_peg_{peg}"
        matching=[peg_name] if witness[since*SUB] and inside[since*SUB] else []
        if pad_any[since*SUB:983*SUB+1].any():
            matching.append("finger_after_release")
        stable=supported[since*SUB:983*SUB+1]
        test(prefix+"_release",[peg_name],matching,stable.all())
        spec["goal"].append(rule(prefix+"_suspended",True,"Assigned peg and free support through frame 983",require=True))
        v[prefix+"_suspended"]=bool(stable.all())
        guard(prefix+"_peg_penetration_mm",max(0.,-1000*hp[:,4].min()) if len(hp) else 0.,1.,1.)
        probes.append(dict(id=prefix+"_suspension_fraction",stage=prefix+"_release",object=obj,kind="min",
            value=stable.mean(),target=1.,tol=.05,unit="1",source="Correct aperture and handle witness without disk, pad or table support",
            origin="guard",required=True))
        diagnostics[obj].update(peg=peg,supported_fraction=stable.mean(),carry_pinch_fraction=ratio,
                                handle_first_frame=float(hp[0,0]/SUB) if len(hp) else None,
                                handle_impulse_Ns=hp[:,3].sum(),sustained_to_final_sample=bool(stable.all()))
    order={name:i for i,(name,*_) in enumerate(STAGES)}
    spec["stages"].sort(key=lambda row:order[row["id"]])
    diagnostics["white_mug"].update(real_span_px=opt["real"]["span_px"],sim_span_px=opt["sim"]["span_px"],
                                    peak_observed=opt["sim"]["peak_observed"])
    diagnostics["pink_mug"].update(real_rim_span_px=opt["pink_reference_px"],sim_rim_span_px=opt["pink_simulated_px"])
    return plain(dict(spec=spec,data=dict(case=spec["case"],events=events,values=v),probes=probes,
                      command_sha256=hashlib.sha256(np.ascontiguousarray(u,dtype="<f8").tobytes()).hexdigest(),
                      diagnostics=diagnostics))


def measure(ep,out,model):
    _check(ep)
    with _modules():
        return _readout(Path(out),_params(model))
