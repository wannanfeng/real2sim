"""Verifier-only measurements from PhysX steps, construction USD and robot inputs."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from .io import ROOT, load, plain, sha
from .protocols import NAMES, PROBES
from .scene import audit


def path_setup():
    for sub in ("real2sim", "wire20b"):
        name = str(ROOT / "scripts" / sub)
        if name not in sys.path:
            sys.path.insert(0, name)


def press_observation(p, imp, spec):
    from common import rotation, strokes
    t = strokes(p)
    down = np.zeros(3, bool)
    hits = []
    for step, x in enumerate(t):
        hits.extend((step, int(i)) for i in np.flatnonzero(~down & (x >= 2.7)))
        down = (down | (x >= 2.7)) & (x > .8)
    ids = [0, 1, 2, 10, 11]
    disp = np.linalg.norm(p[:, ids, :3]-p[:1, ids, :3], axis=-1)*1000
    tilt = np.degrees(np.arccos(rotation(p[:, ids])[:, :, 2, 2].clip(-1, 1)))
    out = dict(sequence=[k for _, k in hits], max_base_drift_mm=disp[:, :3].max(),
               max_digit_drift_mm=disp[:, 3:].max(), max_tilt_deg=tilt.max(),
               reset_after_each=bool((t[[s["window"][1]*8 for s in spec["stages"]]] <= .8).all() and not down.any()),
               outside_pad_events=0)
    events = {s["id"]: [] for s in spec["stages"]}
    for s in spec["stages"]:
        name = s["id"]
        a, b = s["window"]
        start, stop = (a-1)*8+1, b*8+1
        target = s["response"][0]["target"][0]
        out[name+"_triggers"] = [k for n, k in hits if start <= n < stop]
        out[name+"_other_stroke_mm"] = np.delete(t[start:stop], target, 1).max()
    for button in range(3):
        for side in range(2):
            impulse = imp[:, 3+button, 6+2*side:8+2*side].sum(1)
            ix = np.flatnonzero(impulse > 1e-6)
            # Merge chatter up to 50 ms, then count distinct contacts one by one.
            for batch in np.split(ix, np.flatnonzero(np.diff(ix) > 12)+1):
                if not len(batch):
                    continue
                center = float(np.average(batch/8., weights=impulse[batch]))
                for s in spec["stages"]:
                    a, b = s["window"]
                    if a <= center <= b:
                        events[s["id"]].append(["LR"[side]+"-"+NAMES[button], center])
                        break
                else:
                    out["outside_pad_events"] += 1
    return out, events, dict(hit_frames=[[k/8., b] for k, b in hits], peak_stroke_mm=t.max(0))


def wire_observation(p, imp, z, layout, folder):
    from metrics20 import rotation, socket_metrics, wire_metrics, angles
    R = rotation(p)
    from twist20 import audit as insertion_audit
    sm = socket_metrics(p, R)
    insertion = insertion_audit(folder, z, p, sm, save=False)
    _, gaps, _ = wire_metrics(p, R, layout)
    xyz = p[:, :, :3]*1000.
    pads = imp[:, :19, 19:23] > 1e-6
    arm = pads.any(2) | (imp[:, :19, -1] > 1e-6)
    bilateral = pads[:, 1].reshape(len(p), 2, 2).all(2)
    def window(lo, hi):
        return slice(max(0, (lo-1)*8+1), hi*8+1)

    events = {}
    for name, (lo, hi, _) in PROBES.items():
        ix = window(lo, hi)
        active = []
        for j, side in enumerate("LR"):
            if pads[ix, 0, 2*j:2*j+2].any():
                active.append(side+"-strip")
            if bilateral[ix, j].any():
                active.append(side+"-adapter")
        if name == "seat" and (imp[ix, 0, 1] > 1e-6).any():
            active.append("adapter-strip")
        events[name] = [[pair, (lo+hi)/2] for pair in active]

    seated = ((sm["width"] <= np.array([4.4, 1.5])+.05).all(1)
              & (sm["depth"].min(1) >= 14) & (sm["seat_max"] <= 2)
              & (sm["axis"] <= 4) & ~arm[:, 1] & (sm["nearest"] == 3))
    reach = xyz[window(305, 315), 1, 2]
    speed = np.linalg.norm(z["velocity"][window(686, 693), :19, :3], axis=2)*1000
    out = dict(insertion_integrity=insertion['passed'], lift_min_mm=reach.min(), lift_max_mm=reach.max(),
               left_holds_after=bilateral[window(486, 533), 0].reshape(-1, 8).any(1).all(),
               post_transfer_tilt_deg=sm["axis"][window(514, 525)].max(),
               seated_through_end=seated[window(681, 693)].all(),
               before_drift_mm=np.linalg.norm(xyz[:160*8+1, :19]-xyz[0, :19], axis=2).max(),
               unwanted_arm_hits=arm[:, 2:19].any() or arm[window(378, 693), 0].any(),
               end_speed_mm_s=speed.max(), peak_cable_gap_mm=gaps.max(),
               outlet=int(sm["nearest"][-1]), end_tilt_deg=sm["axis"][-1],
               end_strip_xy_mm=xyz[-1, 0, :2])
    for name, a, b in [("drag", 0, 252), ("turn", 252, 415), ("seat", 415, 693)]:
        out[name+"_delta_mm"] = xyz[b*8, 0, :2]-xyz[a*8, 0, :2]
        out[name+"_yaw_deg"] = angles(R[b*8, 0])
        out[name+"_plug_xy_mm"] = xyz[b*8, 18, :2]
    return out, events, dict(insertion=insertion, blade_depth_mm=sm["depth"][-1], min_tail_depth_mm=sm["depth"][-97:].min())


def extract(folder, spec, obs):
    path_setup()
    from arm21 import forward, TRAVEL
    case = spec["case"]
    folder = Path(folder)
    press = case.startswith("17-")
    n = spec.get("frames", {"17-170": 310, "20-238": 694}.get(case))
    if not n or (not press and case != "20-238"):
        raise ValueError("No registered extractor for this case")
    end = (n-1)*8+1
    bodies = 12 if press else 23
    cfg = load(folder/"config.json")
    with (np.load(folder/"states.npz", allow_pickle=False) as s,
          np.load(folder/"substeps.npz", allow_pickle=False) as z,
          np.load(obs, allow_pickle=False) as origin):
        p = z["pose"][:end].astype(float)
        imp = z["imp"][:end]
        if (p.shape != (end, bodies, 7) or imp.shape != (end, bodies+2, bodies+2)
                or not np.isfinite(p).all() or not np.isfinite(imp).all() or (imp < 0).any()
                or not np.allclose(z["t"][:end], np.arange(end)/240., atol=1e-6)
                or not np.array_equal(p[::8], s["pose"][:n])
                or not np.allclose(np.linalg.norm(p[..., 3:], axis=2), 1., atol=5e-6)):
            raise ValueError("Invalid or truncated physics trace")
        if press:
            v, events, d = press_observation(p, imp, spec)
        else:
            v, events, d = wire_observation(p, imp, z, cfg["layout"], folder)
        v.update(audit(folder/"construction.usdc", case, spec))
        q = origin["q"][:n]
        u = np.ascontiguousarray(s["commands"][:n-1], dtype="<f8")
        if u.shape != (n-1, 14) or not np.isfinite(u).all():
            raise ValueError("Invalid robot input")
        ref = forward(q, cfg["params"]["offset"])[0]
        tcp = s["tcp"][:n]
        delta = np.linalg.norm(tcp[:, :, :3, 3]-ref[:, :, :3, 3], axis=-1)*1000
        cos = ((tcp[:, :, :3, :3]*ref[:, :, :3, :3]).sum((2, 3))-1)/2
        du = np.abs(u-q[1:])
        d.update(command_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
                 action_source=cfg["mode"], frames=n, tcp_peak_mm=delta.max(),
                 tcp_rms_mm=np.sqrt(np.mean(delta**2)),
                 tcp_peak_deg=np.degrees(np.arccos(cos.clip(-1, 1))).max(),
                 edited_fraction_vs_follower=(du.max(1)>1e-6).mean(),
                 max_gap_change_mm=du[:, [6, 13]].max()*2000*TRAVEL,
                 params_sha256=sha(folder/"config.json"), obs_sha256=sha(obs),
                 source={k: sha(folder/k) for k in ["states.npz", "substeps.npz", "construction.usdc"]})
    return plain(dict(case=case, values=v, events=events, diagnostics=d))
