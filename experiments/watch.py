"""Watch case, band, bilateral grasp, release and task checks on real time indices."""
from functools import lru_cache
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from .io import ROOT, EXAMPLES, load, plain, sha
from .surface import Surface, local, section_error
from .scene import audit
from .protocols import rule, base, GUARD, SDK
from .priors import propose, pair_mu

FLOW = "Observed wrist and overhead behavior. Force and hidden contact normals are unknown."
LIMITS = dict(surface_p95_mm=1., minimum_section_coverage=.95,
              min_bilateral=.85, max_dropout_ms=50., min_opposed=.8,
              min_lift_mm=25., max_failed_lift_mm=20., min_impulse_ns=1e-6)


def setup():
    core = ROOT/"scripts/flex39c"
    if not core.exists():
        core = ROOT/"projects/39/sim/core"
    if str(core) not in sys.path:
        sys.path.insert(0,str(core))


def members(i):
    return [i]+list(range(15+8*(i-5),23+8*(i-5))) if 5<=i<=7 else [i]


def watch_assets(folder):
    from pxr import Usd, UsdPhysics as P, UsdGeom
    setup()
    from geometry39 import geo, half
    stage = Usd.Stage.Open(str(folder/"construction.usdc"))
    def body(k):
        return stage.GetPrimAtPath(f"/World/E000/D{k:02d}")
    def shapes(k):
        return [p for p in body(k).GetChildren() if p.HasAPI(P.CollisionAPI)
                and P.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    def material(k):
        targets = {str(x) for p in shapes(k) for x in p.GetRelationship("material:binding:physics").GetTargets()}
        if len(targets)!=1:
            raise ValueError("Unresolved material bindings")
        m = stage.GetPrimAtPath(targets.pop())
        return dict(static=m.GetAttribute("physics:staticFriction").Get(),
                    dynamic=m.GetAttribute("physics:dynamicFriction").Get(),
                    mode=m.GetAttribute("physxMaterial:frictionCombineMode").Get())
    checks, details = {}, {}
    x,z = np.meshgrid(np.arange(-14.,14.1,.25),np.arange(-2.5,4.6,.25))
    for i in (5,6,7):
        label = "case_"+str(i)
        v,t,_ = geo(i)
        pieces = []
        for shape in shapes(i):
            if P.MeshCollisionAPI(shape).GetApproximationAttr().Get() != "convexHull":
                raise ValueError("Expected explicitly authored convex watch hulls")
            m = np.asarray(UsdGeom.Xformable(shape).GetLocalTransformation()).T
            points = (np.asarray(shape.GetAttribute("points").Get(),float)@m[:3,:3].T+m[:3,3])*1000.
            pieces.append(points[ConvexHull(points).simplices])
        collision = np.concatenate(pieces)
        a = v[np.abs(v[:,0])<=half(i)+.02]
        b = collision.reshape(-1,3)
        checks[label+"_extent_ok"] = bool(np.allclose([a.min(0),a.max(0)], [b.min(0),b.max(0)],atol=.05))
        sides = section_error(v[t],collision,x,z)
        checks[label+"_section_ok"] = all(
            d["coverage"]>=LIMITS["minimum_section_coverage"] and d["phantom_rays"]==0
            and d["excess_p95_mm"]<=LIMITS["surface_p95_mm"] and d["deficit_p95_mm"]<=LIMITS["surface_p95_mm"]
            for d in sides.values())
        mass = 1000*sum(P.MassAPI(body(k)).GetMassAttr().Get() for k in members(i))
        mat = material(i)
        pairs = {str(k):pair_mu(material(k), mat) for k in range(11,15)}
        details[label] = dict(sections=sides, collider_count=len(pieces), total_mass_g=mass,
            case_material=mat, effective_pairs=pairs,
            mass_prior=propose(("digital" if i==5 else "analog")+"_watch_total_g",current=mass),
            mu_prior=propose("pad_pair_static_mu",current=pairs["11"]["static"]))
    return plain(checks), plain(details)


def read_contacts(path,n,points=False):
    """Use the pre-step frame for positions reported by the discrete solver."""
    hits = []
    with path.open() as f:
        for r in csv.DictReader(f):
            frame,sub = int(r["frame"]),int(r["step"])
            if frame>=n:
                continue
            if not 0<=sub<8 or frame<1:
                raise ValueError("Unexpected contact clock")
            i,j = int(r["i"]),int(r["j"])
            sign=1.
            if 11<=j<15:
                i,j=j,i
                sign=-1.
            if not 11<=i<15 or j in (39,40) or 11<=j<15:
                continue
            normal=[sign*float(r["n"+axis]) for axis in "xyz"] if points else [0.]*3
            hits.append([(frame-1)*8+sub,i,j,float(r["impulse_Ns"]),
                         *[float(r[k+"_mm"]) for k in "xyz"],float(r["sep_mm" if points else "min_sep_mm"]),*normal])
    x = np.array(hits,float).reshape(-1,11)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite contact records")
    return x[x[:,3]>LIMITS["min_impulse_ns"]]


def longest_off(signal):
    ix = np.flatnonzero(np.r_[True,signal,True])
    return float((np.diff(ix).max()-1)*1000/240.)


def other_grasps(contacts, start, end, pad, target):
    """Return the longest continuous bilateral pinch on any other item."""
    stop=end*8
    first=(start-1)*8
    x=contacts
    x=x[(x[:,0]>=first)&(x[:,0]<stop)&np.isin(x[:,1],[pad,pad+1])]
    found={}
    for i in range(8):
        if i==target:
            continue
        selected=x[np.isin(x[:,2],members(i))]
        if not len(selected):
            continue
        touch=np.zeros((stop-first,2),bool)
        touch[selected[:,0].astype(int)-first,selected[:,1].astype(int)-pad]=True
        active=touch.all(axis=1)
        starts=np.flatnonzero(np.diff(np.r_[0,active,0])==1)
        ends=np.flatnonzero(np.diff(np.r_[0,active,0])==-1)
        if len(starts):
            k=int(np.argmax(ends-starts))
            found[str(i)]=dict(first_frame=(first+int(starts[k])+1)/8.,
                               through_frame=(first+int(ends[k]))/8.,
                               longest_ms=int(ends[k]-starts[k])*1000./240.)
    return found


def grasp(e, contacts, poses, meshes):
    item, side = e["object"], e["side"]
    pad = 11+side*2
    lo,hi = (e["start"]-1)*8,e["end"]*8
    a = contacts
    sel = ((a[:,0]>=lo)&(a[:,0]<hi)&np.isin(a[:,1],[pad,pad+1])&np.isin(a[:,2],members(item)))
    a = a[sel]
    times = a[:,0].astype(int)
    touched = np.zeros((hi-lo,2),bool)
    correct = touched.copy()
    positions = np.full((hi-lo,2,3),np.nan)
    strength = np.zeros((hi-lo,2))
    who = np.full((hi-lo,2),-1)
    normals = np.zeros_like(positions)
    for step,k,j,w,x,y,z,sep,nx,ny,nz in a:
        index = int(step)-lo,int(k)-pad
        touched[index] = True
        if e["expected_part"]!="any" and (e["expected_part"]=="strap") != (j>=15):
            continue
        correct[index] = True
        if w>strength[index]:
            positions[index]=[x,y,z]
            strength[index]=w
            who[index]=j
            normals[index]=[nx,ny,nz]
    dual = correct.all(1)
    both = touched.all(1)
    # Project contact witnesses and the case origin on the instantaneous closure axis.
    left = poses[lo:hi,pad,:3]*1000.
    right = poses[lo:hi,pad+1,:3]*1000.
    span = np.linalg.norm(right-left,axis=1)
    axis = (right-left)/np.maximum(span[:,None],1e-12)
    dot = lambda delta: np.sum(delta*axis,axis=1)
    width = dot(positions[:,1]-positions[:,0])
    case = poses[lo:hi,item,:3]*1000.
    opposed = dual & (width>.25)
    if e["expected_part"]!="strap":
        opposed &= (dot(case-positions[:,0])>0)&(dot(positions[:,1]-case)>0)
        opposed &= (who[:,0]==who[:,1])
    else:
        # A folded strap can contact two distinct links on opposite sides of the fold.
        mid = (left+right)/2
        opposed &= (dot(mid-positions[:,0])>=-.25)&(dot(positions[:,1]-mid)>=-.25)
    def window(bounds):
        x,y=bounds
        return slice(max(0,(x-1)*8-lo),min(hi-lo,y*8-lo))
    carry = window(e["carry"] or e["close"])
    normal_mask = (np.linalg.norm(normals,axis=2)>.9).all(1)
    normal_cosine = np.einsum("ij,ij->i",normals[:,0],normals[:,1])
    normal_fraction = None
    if normal_mask[carry].any():
        normal_fraction=float((normal_cosine[carry][normal_mask[carry]]<-.5).mean())
        opposed &= (~normal_mask)|(normal_cosine<-.5)
    wrong=other_grasps(contacts,*(e["carry"] or e["close"]),pad,item)
    acquisition = window([e["close"][0]-6,e["close"][1]+6])
    release = window([e["release"][1]+1,e["end"]])
    if not len(dual[carry]) or not len(both[release]):
        raise ValueError("No carry or post-release samples")
    airborne = poses[lo+1:hi+1,item,2]*1000
    # For the failed pinch, require no meaningful lift even if there was contact.
    rise = float(airborne.max()-airborne[0])
    contact = bool(touched[acquisition].any()) if e["outcome"]=="failed" else bool(dual[acquisition].any())
    duty = dual[carry].mean()
    control_gap = span[carry]-5.4
    record = dict(id=e["id"], expected_part=e["expected_part"], contact=contact,
                  other_pinches=wrong,other_pinch_ms=max((v["longest_ms"] for v in wrong.values()),default=0.),
                  opposed_normal_fraction=normal_fraction,
                  dual_any_fraction=both[carry].mean(),dual_part_fraction=duty,
                  opposed_fraction=opposed[carry].mean(), longest_dropout_ms=longest_off(dual[carry]),
                  peak_lift_mm=rise, carry_width_mm=np.median(control_gap),
                  post_release_clear=not touched[release].any(), parts_per_finger={},
                  contact_surface_mm={}, max_penetration_mm=max(0.,-a[:,7].min()) if len(a) else 0.)
    for finger in (pad,pad+1):
        mask = a[:,1]==finger
        j = str(finger)
        record["parts_per_finger"][j] = {str(k):int((a[mask,2]==k).sum()) for k in members(item) if (a[mask,2]==k).any()}
        # Surface distances apply to watch cases only. Band and solid surfaces have different frames.
        if item<5:
            continue
        mask &= a[:,2]==item
        if not mask.any():
            continue
        xyz = a[mask,4:7]
        sd = {}
        for k, obj in (("watch",item),("pad",finger)):
            d = meshes(obj).distance(local(xyz,poses[times[mask],obj]))
            peak = d.argmax()
            weights=a[mask,3]
            sd[k] = dict(median=np.median(d),p95=np.percentile(d,95),maximum=d[peak],
                         impulse_fraction_over_1mm=weights[d>1.].sum()/weights.sum(),
                         frame=round((times[mask][peak]+1)/8.,3),samples=len(d))
        record["contact_surface_mm"][j] = sd
    return plain(record)


def measure(folder, annotations, obs):
    setup()
    from geometry39 import geo
    from geometry19 import finger_mesh
    from arm21 import forward, TRAVEL
    n = annotations["frames"]
    spec = base(f"39-{annotations['episode']}")
    cfg = load(folder/"recipe.json")
    s = np.load(folder/"states.npz",allow_pickle=False)
    z = np.load(folder/"substeps.npz",allow_pickle=False)
    poses = z["pose"][:(n-1)*8+1].astype(float)
    if (poses.shape!=((n-1)*8+1,39,7) or not np.isfinite(poses).all() or
            not np.array_equal(poses[::8],s["pose"][:n]) or
            not np.allclose(z["t"][:len(poses)],np.arange(len(poses))/240,atol=1e-6) or
            not np.allclose(np.linalg.norm(poses[:,:,3:],axis=2),1.,atol=1e-5)):
        raise ValueError("Incorrect substep alignment or incomplete trial")
    values = audit(folder/"construction.usdc",spec["case"])
    asset, info = watch_assets(folder)
    values.update(asset)
    spec["assets"] += [rule("passive_band_axes",True,gate=True)]
    for key in asset:
        spec["assets"].append(rule(key,True,SDK,require=True))
    @lru_cache(None)
    def meshes(i):
        if i>=11:
            return Surface(finger_mesh()[i-11]*1000.)
        v,t,_ = geo(i)
        return Surface(v[t])
    records = []
    events = {}
    contacts = read_contacts(folder/"contacts.csv",n)
    # Cross-check the shape-level records against the independent frame aggregation.
    hits = np.load(folder/"hits.npz",allow_pickle=False)["imp"][:n]
    observed = np.zeros((n,4,39),float)
    rows = contacts[:,0].astype(int)//8+1
    np.add.at(observed,(rows,contacts[:,1].astype(int)-11,contacts[:,2].astype(int)),contacts[:,3])
    targets = list(range(11))+list(range(15,39))
    if (not np.isfinite(hits).all() or hits.shape!=(n,41,41) or
            not np.allclose(observed[:,:,targets],hits[:,11:15,:39][:,:,targets],atol=5e-5,rtol=1e-4)):
        raise ValueError("Shape contact evidence and frame sums disagree")
    raw_path=folder/"pad_points.csv"
    granularity="impulse_centroids"
    if raw_path.is_file():
        pts=read_contacts(raw_path,n,True)
        if len(pts) and not np.allclose(np.linalg.norm(pts[:,8:],axis=1),1.,atol=.002):
            raise ValueError("Invalid point normals")
        measured=np.zeros_like(observed)
        np.add.at(measured,(pts[:,0].astype(int)//8+1,pts[:,1].astype(int)-11,
                           pts[:,2].astype(int)),pts[:,3])
        items=[5,6,7]+list(range(15,39))
        if not np.allclose(measured[:,:,items],observed[:,:,items],atol=5e-5,rtol=1e-4):
            raise ValueError("Individual point log is incomplete or inconsistent")
        contacts=np.concatenate([contacts[~np.isin(contacts[:,2],items)],pts])
        granularity="individual_points"
    spec["profile"]="39-grasp-v2"
    for e in annotations["events"]:
        r = grasp(e,contacts,poses,meshes)
        records.append(r)
        name = e["id"]
        pair = "LR"[e["side"]]+"-"+str(e["object"])+"-"+e["expected_part"]
        # Binary window probe. The midpoint does not imply sub-frame real timing.
        midpoint = sum(e["close"])/2.
        events[name] = [[pair,midpoint]] if r["contact"] else []
        responses = []
        def test(field, target, kind="exact", tol=None, required=True, src=GUARD):
            k=name+"_"+field
            responses.append(rule(k,target,src,kind,tol,require=required))
            values[k]=r.get(field)
        test("post_release_clear",True)
        test("other_pinch_ms",50.,"max",50.,src="Sustained two-finger contact with a different item during the declared window")
        if e["outcome"]=="failed":
            test("peak_lift_mm",LIMITS["max_failed_lift_mm"],"max",20.)
        else:
            test("dual_part_fraction",LIMITS["min_bilateral"],"min",.20)
            test("opposed_fraction",LIMITS["min_opposed"],"min",.20)
            test("longest_dropout_ms",LIMITS["max_dropout_ms"],"max",50.)
            if "tcp_rise_mm" in e and e["expected_part"]!="strap":
                test("peak_lift_mm",e["tcp_rise_mm"],"abs",35.,False,"Follower FK lift proxy, not measured object height")
            r["leaves_table"]=r["peak_lift_mm"]>=LIMITS["min_lift_mm"]
            test("leaves_table",True)
            if "gap_mm" in e:
                test("carry_width_mm",e["gap_mm"],"abs",6.,False,"Nominal follower aperture proxy")
        if e["object"] in (5,6,7) and e["expected_part"]=="case":
            distances = [pair[who]["p95"] for pair in r["contact_surface_mm"].values() for who in ("watch","pad")]
            if distances:
                r["surface_p95_mm"]=max(distances)
            # Missing evidence remains missing without changing the reference.
            test("surface_p95_mm",LIMITS["surface_p95_mm"],"max",1.,
                 src="P95 contact witness distance to SDK case and vendor finger triangles")
        spec["stages"].append(dict(id=name,events=[[pair,midpoint]],window=[e["start"],e["end"]],
                                   tol_frames=0,source=e["evidence"],response=responses))
    end = poses[-1]
    for key,b in {**annotations.get("other_target_bins",{}),**annotations["target_bins"]}.items():
        i=int(key)
        rel = Rotation.from_quat(end[b,3:]).inv().apply((end[members(i),:3]-end[b,:3])*1000)
        allowed = np.array([107.5,57.5])+np.clip((rel[:,2:3]-2.)/103,0.,1.)*[24.,16.5]
        inside = (np.abs(rel[:,:2])<=allowed).all(1)&(rel[:,2]>0)&(rel[:,2]<110)
        k = f"body_{i}_in_bin_{b}"
        values[k]=bool(inside.all())
        spec["goal"].append(rule(k,True,"Task instruction and final center positions, including each band link",require=True))
    spec["protection"] += [rule("no_fall",True,require=True),rule("quiet_end",True,require=True)]
    values["no_fall"]=bool(poses[:,targets,2].min()>-.01)
    values["quiet_end"]=bool(np.linalg.norm(poses[-1,targets,:3]-poses[-81,targets,:3],axis=1).max()<.005)
    if annotations["episode"]==487:
        for i in range(5):
            axis=Rotation.from_quat(end[i,3:]).as_matrix()[2,2]
            k=f"body_{i}_final_tilt_deg"
            values[k]=float(np.degrees(np.arccos(np.clip(axis,-1,1))))
            if i<2:
                spec["protection"].append(rule(k,90.,FLOW,"abs",30.,require=True))
            else:
                spec["protection"].append(rule(k,35.,FLOW,"max",20.,require=True))
        for i in (5,6,7):
            k=f"body_{i}_end_span_mm"
            ids=members(i)
            values[k]=float(1000*np.linalg.norm(end[ids[5],:3]-end[ids[8],:3]))
            spec["protection"].append(rule(k,155 if i==5 else 50,FLOW,"min" if i==5 else "max",30.,require=True))
    cmd=np.ascontiguousarray(s["commands"][:n-1],dtype="<f8")
    q=np.load(obs,allow_pickle=False)["q"][:n]
    if cmd.shape!=(n-1,14) or q.shape!=(n,14) or not np.isfinite(cmd).all():
        raise ValueError("Control shape or clock mismatch")
    ref=forward(q,cfg["params"]["offset"])[0]
    tcp=s["tcp"][:n]
    delta=np.linalg.norm(tcp[:,:,:3,3]-ref[:,:,:3,3],axis=-1)*1e3
    cos=((tcp[:,:,:3,:3]*ref[:,:,:3,:3]).sum((2,3))-1)/2
    du=np.abs(cmd-q[1:])
    from .cooked import compare
    d=dict(cooked_contact=compare(folder,poses),asset_audit=info, contact_granularity=granularity, grasps=records, thresholds=LIMITS, frames=n,
           command_sha256=hashlib.sha256(cmd.tobytes()).hexdigest(), obs_sha256=sha(obs),
           action_source=cfg.get("mode","replay"),tcp_peak_mm=delta.max(),tcp_rms_mm=np.sqrt(np.mean(delta**2)),
           tcp_peak_deg=np.degrees(np.arccos(cos.clip(-1,1))).max(),
           edited_fraction_vs_follower=(du.max(1)>1e-6).mean(),max_gap_change_mm=du[:,[6,13]].max()*2000*TRAVEL,
           source={k:sha(folder/k) for k in ("construction.usdc","recipe.json","contacts.csv","substeps.npz","states.npz","hits.npz")})
    if raw_path.is_file():
        d["source"]["pad_points.csv"]=sha(raw_path)
    return plain(spec),plain(dict(case=spec["case"],values=values,events=events,diagnostics=d)),plain(records)
