"""Cup cover and reveal CRF on episode 130."""
import hashlib
import sys
import numpy as np
from .io import ROOT, load, sha, plain
from .protocols import rule, base, GUARD
from .scene import audit
from .priors import propose


def measure(folder, definition, obs):
    sys.path.insert(0, str(ROOT/"scripts/cover13"))
    from evaluate13 import sub_geometry, OBJECTS
    from arm21 import forward, TRAVEL
    spec = base(definition["case"])
    n = definition["frames"]
    cfg = load(folder/"config.json")
    z = np.load(folder/"substeps.npz",allow_pickle=False)
    s = np.load(folder/"states.npz",allow_pickle=False)
    p, imp = z["pose"], z["imp"]
    if (p.shape != ((n-1)*8+1,10,7) or imp.shape!=(len(p),12,12)
            or not np.isfinite(p).all() or not np.isfinite(imp).all()
            or not np.array_equal(p[::8],s["pose"]) or not np.allclose(z["t"], np.arange(len(p))/240.)):
        raise ValueError("Inconsistent cover trace")
    ref_params = load(ROOT/"scripts/cover13/world.json")
    _, x, tilt, low, margin, inside = sub_geometry(p,ref_params)
    v = audit(folder/"construction.usdc",spec["case"])
    spec["assets"].append(rule("block_size_ok",True,gate=True))
    events = {}
    for j, e in enumerate(definition["events"]):
        i = OBJECTS.index(e["cup"])
        arm = e["arm"]
        name = e["kind"]+"_"+str(i)
        g,b,h = e["grip_frame"],e["opening_frame"],e["peak_tcp_frame"]
        sel = slice((g+5)*8,(b-5)*8+1)
        pads = 6 if arm=="left" else 8
        pair = arm+"-"+e["cup"]
        both = (imp[:,i,pads:pads+2]>1e-6).all(1)
        contact = both[(h-4)*8:(h+4)*8+1].mean()>=.5
        events[name] = [[pair,h]] if contact else []
        obs_source = "Real wrist and aperture windows. FK rise is a tool motion proxy."
        after = [215,397,538,763,931,1074][j]
        v.update({name+"_hold":both[sel].mean(), name+"_rim_mm":low[h*8,i],
                  name+"_clear":not (imp[(b+5)*8:(b+8)*8+1,i,6:10]>1e-6).any(),
                  name+"_covered":inside[after*8,i]})
        spec["stages"].append(dict(id=name,window=[g,b],source=obs_source,tol_frames=0,
            events=[[pair,h]],response=[
                rule(name+"_hold",.85,GUARD,"min",.2,require=True),
                rule(name+"_rim_mm",20.,obs_source,"min",20.,require=True),
                rule(name+"_clear",True,obs_source,require=True),
                rule(name+"_covered",e["kind"]=="cover",obs_source,require=True)]))
    for a in definition["cups"]+definition["blocks"]:
        i = OBJECTS.index(a["object"])
        key = f"xy_{a['frame']}_{i}_mm"
        spec["protection"].append(rule(key,a["xy_mm"],"Overhead center estimate","vector",
                                      15. if i<3 else 8.,require=True))
        v[key] = x[a["frame"]*8,i,:2]
    spec["protection"].extend([rule("block_drift_mm",8.,GUARD,"max",8.,require=True),
                               rule("block_tilt_deg",5.,GUARD,"max",5.,require=True),
                               rule("wrong_contact",False,GUARD,require=True)])
    v["block_drift_mm"] = np.linalg.norm(x[:,3:6]-x[:1,3:6],axis=2).max()
    v["block_tilt_deg"] = tilt[:,3:6].max()
    v["wrong_contact"] = any((imp[:,i,[k for k in range(12)
            if k not in (i,i+3,pad,pad+1,10)]]>1e-6).any() for i,pad in enumerate((6,8,8)))
    spec["goal"] = [rule("all_covered",True,require=True),rule("all_revealed",True,require=True)]
    v.update(all_covered=inside[578*8].all(), all_revealed=not inside[-1].any())
    u = np.ascontiguousarray(s["commands"],dtype="<f8")
    q = np.load(obs,allow_pickle=False)["q"]
    ref = forward(q,ref_params["offset"])[0]
    tcp = s["tcp"]
    delta = np.linalg.norm(tcp[:,:,:3,3]-ref[:,:,:3,3],axis=2)*1000.
    du = np.abs(u-q[1:])
    cos = ((tcp[:,:,:3,:3]*ref[:,:,:3,:3]).sum((2,3))-1)/2
    d = dict(cup_mass_prior=propose("stacking_cup_mass_g",current=cfg["params"]["cup_mass"]*1e3),
             command_sha256=hashlib.sha256(u.tobytes()).hexdigest(), obs_sha256=sha(obs),
             action_source=cfg["mode"],frames=n,tcp_peak_mm=delta.max(),
             tcp_peak_deg=np.degrees(np.arccos(cos.clip(-1,1))).max(), tcp_rms_mm=np.sqrt(np.mean(delta**2)),
             edited_fraction_vs_follower=(du.max(1)>1e-6).mean(), max_gap_change_mm=du[:,[6,13]].max()*2000*TRAVEL,
             source={k:sha(folder/k) for k in ("construction.usdc","config.json","substeps.npz","states.npz")})
    return spec,plain(dict(case=spec["case"],values=v,events=events,diagnostics=d))
