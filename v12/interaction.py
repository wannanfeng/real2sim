"""Read-only interaction gates. One report row per registered event.

A frame label is the interval ending at that frame. Solver contacts retain
subframe timing. Pose, height and contact measurements are independent tests.
No inferred contact is written to the physical environment.
"""
from pathlib import Path

import numpy as np

from experiments.io import load, plain
from v11.worker import adapter
from . import interaction_sources as src


# Engineering guards, never reported as measured contact forces or ground truth.
LIMITS = dict(min_dual_fraction=.85, min_opposed_fraction=.80, max_dropout_ms=50.,
              max_penetration_p95_mm=2., max_penetration_mm=4.,
              max_relative_p95_mm=10., max_relative_p95_deg=15.,
              max_gap_error_mm=.01, min_airborne_ms=100., min_clearance_mm=10.,
              close_slack_frames=6, release_slack_frames=3, max_failed_lift_mm=20.)


def duration(mask, sub):
    ix = np.flatnonzero(np.r_[True, ~np.asarray(mask, bool), True])
    return (np.diff(ix).max()-1)*1000/(sub*30)


def first(mask, sub, offset=0):
    idx = np.flatnonzero(mask)
    return (idx[0]+offset)/sub if len(idx) else None


def row(w, source, metrics, failures):
    return dict(stage=w["id"], object=w["object"], start=w["start"], end=w["end"],
                arm=w["arm"], source=source, metrics=metrics,
                frame=metrics.get("check_frame", w.get("peak_frame", w["start"])),
                status="fail" if failures else "pass",
                reason=", ".join(failures) or "Observed interaction satisfies the registered checks",
                failed_checks=failures)


def gap_audit(t, side, span):
    """Driver origin separation minus both nominal 2.7 mm finger offsets."""
    pad = t.first_pad+2*side
    actual = np.linalg.norm(t.p[:, pad+1, :3] - t.p[:, pad, :3], axis=1)*1000 - 5.4
    commanded = np.interp(np.arange(len(t.p))/t.sub, np.arange(len(t.q)), t.aperture(side))
    return np.max(np.abs(actual[span]-commanded[span]))


class Pinch:
    """Simultaneous load witnesses on the intended part, in both local frames."""

    def __init__(self, t, contacts, item, hand, part, h):
        self.t, self.item, self.hand, self.part, self.h = t, item, hand, part, h
        n = len(t.p)
        pad = t.first_pad+2*hand
        self.pad, self.detail = pad, contacts.detail
        x, labels = contacts.target(item, pad)
        self.any = np.zeros(n, bool)
        self.any[x[:, 0].astype(int)] = True
        if part != "any":
            x = x[labels == part]
        # Pick the strongest witness per finger per step, irrespective of file order.
        idx = x[:, 0].astype(int)*2+x[:, 1].astype(int)-pad
        keep = np.lexsort((-x[:, 3], idx))
        keep = keep[np.unique(idx[keep], return_index=True)[1]]
        strong = np.zeros((2*n, 11))
        strong[idx[keep]] = x[keep]
        strong = strong.reshape(n, 2, 11)
        self.strong = strong
        self.dual = (strong[:, :, 3] > 1e-7).all(axis=1)
        self.records = x
        # PhysX witnesses describe the pre-step surface. Store their time at the
        # end of this substep for comparison with the frame's impulse integral.
        pre = np.maximum(0, np.arange(n)-1)
        fingers = t.p[pre, pad:pad+2, :3]*1000
        delta = fingers[:, 1]-fingers[:, 0]
        axis = delta/np.maximum(1e-12, np.linalg.norm(delta, axis=1)[:, None])
        pos = strong[:, :, 4:7]
        dot = lambda v: np.sum(v*axis, axis=1)
        center = t.p[pre, item, :3]*1000
        opposed = self.dual & (dot(pos[:, 1]-pos[:, 0]) > .25)
        if part in ("wall", "post"):
            # Use the section at the witnesses, not the projected foot of a
            # tall object. A tilted gripper can miss its base by many cm.
            up = src.rotation(t.p[pre, item])[:, :, 2]
            level = np.sum((pos.mean(axis=1)-center)*up, axis=1)
            center = center+level[:, None]*up
        if part == "wall":
            # A rim grasp spans one wall, not the entire cup. The SDK cup
            # centerline must be on the same side of both loaded fingers.
            opposed &= dot(pos[:, 0]-center)*dot(pos[:, 1]-center) > 0
        elif part == "strap":
            mid = fingers.mean(axis=1)
            opposed &= (dot(pos[:, 1]-mid) >= -.25) & (dot(mid-pos[:, 0]) >= -.25)
        else:
            opposed &= (dot(center-pos[:, 0]) > 0) & (dot(pos[:, 1]-center) > 0)
        if part in ("case", "strap"):
            opposed &= np.sum(strong[:, 0, 8:]*strong[:, 1, 8:], axis=1) < -.5
        self.opposed = opposed
        # Track pinching a bystander with the same pair of fingers.
        mask = np.isin(contacts.records[:, 1], [pad, pad+1]) & (contacts.owners != item)
        foreign, owners = contacts.records[mask], contacts.owners[mask]
        self.wrong = {}
        for owner in np.unique(owners):
            touched = np.zeros((n, 2), bool)
            r = foreign[owners == owner]
            touched[r[:, 0].astype(int), r[:, 1].astype(int)-pad] = True
            self.wrong[int(owner)] = touched.all(axis=1)

    def witnesses(self, s):
        k = self.records[:, 0]
        x = self.records[(k >= s.start) & (k < s.stop)]
        if not len(x):
            return dict(samples=0, local_mm=[], penetration_p95_mm=None, penetration_peak_mm=None)
        d = np.maximum(0., -x[:, 7])
        locations = []
        for pad in (self.pad, self.pad+1):
            y = x[x[:, 1] == pad]
            if not len(y):
                continue
            k = y[:, 0].astype(int)-1
            # Contact locations refer to the loaded member, including individual links.
            for body in np.unique(y[:, 2].astype(int)):
                m = y[:, 2] == body
                p = self.t.p[k[m], body]
                loc = np.einsum("ni,nij->nj", y[m, 4:7]-1000*p[:, :3], src.rotation(p))
                locations.append(dict(pad=pad, body=body, median=np.median(loc, axis=0),
                                      total_impulse_Ns=y[m, 3].sum(), samples=len(loc)))
        return dict(samples=len(x), local_mm=locations, penetration_p95_mm=np.percentile(d, 95),
                    penetration_peak_mm=d.max(), worst_frame=x[d.argmax(), 0]/self.t.sub)

    def acquire(self, bounds, failed=False):
        t = self.t
        lo, hi = bounds
        a, b = max(0, lo-LIMITS["close_slack_frames"]), min(len(t.q)-1, hi+LIMITS["close_slack_frames"])
        s = t.window(a, b)
        f = first(self.dual[s], t.sub, s.start)
        w = self.witnesses(s)
        m = dict(window=bounds, first_touch_frame=first(self.any[s], t.sub, s.start),
                 first_dual_frame=f, measured_gap_at_close_mm=t.aperture(self.hand)[hi],
                 measured_grip_effort_at_close=t.effort[hi, 7*self.hand+6],
                 pad_gap_error_mm=gap_audit(t, self.hand, s),
                 detail=self.detail, target_part=self.part, witnesses=w)
        errors = []
        if failed:
            if not self.any[s].any():
                errors.append("recorded attempt has no contact")
        elif f is None:
            errors.append("no simultaneous target-part contact at closure")
        if m["pad_gap_error_mm"] > LIMITS["max_gap_error_mm"]:
            errors.append("recorded opening not followed")
        if w["samples"] and w["penetration_peak_mm"] > LIMITS["max_penetration_mm"]:
            errors.append("excess penetration on acquisition")
        return m, errors

    def hold(self, bounds, require_air=True):
        t, i, pad = self.t, self.item, self.pad
        s = t.window(*bounds)
        p = t.p[s]
        hand = src.rotation(p[:, pad])
        origin = p[:, pad:pad+2, :3].mean(axis=1)
        rel = np.einsum("nji,nj->ni", hand, p[:, i, :3]-origin)*1000
        orientation = hand.swapaxes(1, 2) @ src.rotation(p[:, i])
        distance = np.linalg.norm(rel-rel[0], axis=1)
        angle = np.degrees(np.arccos(np.clip(((orientation*orientation[0]).sum(axis=(1, 2))-1)/2, -1, 1)))
        dual = self.dual[s]
        air = self.h[s] > LIMITS["min_clearance_mm"]
        wrong = {str(k): duration(mask[s], t.sub) for k, mask in self.wrong.items() if mask[s].any()}
        w = self.witnesses(s)
        # YAM fingertip midpoint is 13 mm along local tool Z from pad origins.
        # This is locked-motion FK, a displacement proxy for an object in hand.
        tool = origin*1000 + 13*hand[:, :, 2]
        obj_delta = 1000*(p[-1, i, :3]-p[0, i, :3])
        m = dict(window=bounds, dual_fraction=dual.mean(), opposed_fraction=self.opposed[s].mean(),
                 longest_dropout_ms=duration(~dual, t.sub), wrong_pinch_ms=wrong,
                 last_dual_frame=(s.start+np.flatnonzero(dual)[-1])/t.sub if dual.any() else None,
                 first_airborne_frame=first(air, t.sub, s.start),
                 longest_supported_air_ms=duration(air & dual, t.sub),
                 peak_clearance_mm=self.h[s].max(), min_clearance_mm=self.h[s].min(),
                 root_rise_mm=1000*(p[:, i, 2].max()-t.p[0, i, 2]),
                 relative_p95_mm=np.percentile(distance, 95), relative_p95_deg=np.percentile(angle, 95),
                 translation_mm=obj_delta, measured_tool_delta_mm=tool[-1]-tool[0],
                 delta_difference_mm=obj_delta-(tool[-1]-tool[0]),
                 nominal_gap_median_mm=np.median(t.aperture(self.hand)[bounds[0]:bounds[1]+1]),
                 pad_gap_error_mm=gap_audit(t, self.hand, s), witnesses=w)
        errors = []
        if dual.mean() < LIMITS["min_dual_fraction"]:
            errors.append("insufficient bilateral support on intended part")
        if m["opposed_fraction"] < LIMITS["min_opposed_fraction"]:
            errors.append("insufficient opposed contacts")
        if m["longest_dropout_ms"] > LIMITS["max_dropout_ms"]:
            errors.append("interrupted pinch")
        if max(wrong.values(), default=0) > LIMITS["max_dropout_ms"]:
            errors.append("wrong object pinched")
        if require_air and m["longest_supported_air_ms"] < LIMITS["min_airborne_ms"]:
            errors.append("no sustained supported lift")
        if m["pad_gap_error_mm"] > LIMITS["max_gap_error_mm"]:
            errors.append("recorded opening not followed")
        if self.part != "strap" and dual.any() and (
                m["relative_p95_mm"] > LIMITS["max_relative_p95_mm"]
                or m["relative_p95_deg"] > LIMITS["max_relative_p95_deg"]):
            errors.append("object slipped or rotated in grasp")
        if w["samples"] and (w["penetration_p95_mm"] > LIMITS["max_penetration_p95_mm"]
                             or w["penetration_peak_mm"] > LIMITS["max_penetration_mm"]):
            errors.append("excess penetration during hold")
        return m, errors

    def release(self, bounds, end, failed=False):
        t = self.t
        lo, hi = bounds
        a = max(0, lo-LIMITS["release_slack_frames"])
        s = t.window(a, end)
        active = np.flatnonzero(self.any[s])+s.start
        bilateral = np.flatnonzero(self.dual[s])+s.start
        last = bilateral[-1]/t.sub if len(bilateral) else None
        m = dict(window=bounds, last_dual_frame=last,
                 last_touch_frame=active[-1]/t.sub if len(active) else None,
                 measured_gap_before_mm=t.aperture(self.hand)[a], measured_gap_after_mm=t.aperture(self.hand)[hi],
                 clearance_at_open_mm=self.h[lo*t.sub], end_clearance_mm=self.h[end*t.sub],
                 release_to_end_mm=1000*(t.p[end*t.sub, self.item, :3]-t.p[lo*t.sub, self.item, :3]))
        errors = []
        if not failed and last is None:
            errors.append("grasp lost before release")
        if len(active) and active[-1] > hi*t.sub:
            errors.append("late contact after release")
        # Annotated RGB windows can end before the measured grip opens.
        # Keep both clocks. A late contact is still reported against the
        # original label even when opening follows that estimate.
        hi_pad = min(end, hi+LIMITS["release_slack_frames"])
        measured = t.aperture(self.hand)
        opening = np.flatnonzero(measured[a:hi_pad+1] > measured[a]+1.)
        m["opening_frame_plus_1mm"] = int(a+opening[0]) if len(opening) else None
        if not failed and not len(opening):
            errors.append("no recorded opening within allowed timing uncertainty")
        return m, errors


def inside_bin(pose, item, target):
    """Center occupancy relative to the *moving* bin, including passive links."""
    from experiments.watch import members
    rel = pose[:, members(item), :3]-pose[:, target:target+1, :3]
    local = np.einsum("nkj,nji->nki", rel, src.rotation(pose[:, target]))*1000
    width = [107.5, 57.5]+np.clip((local[:, :, 2:3]-2.)/103., 0., 1.)*[24., 16.5]
    return ((np.abs(local[:, :, :2]) <= width).all(axis=2)
            & (local[:, :, 2] > 0) & (local[:, :, 2] < 110)).all(axis=1)


def transfers(t, case, run):
    from v11.watch import source
    ann = load(source(case["episode"])/"annotations.json")
    contacts = src.watch_logs(t, run)
    bins = {**ann["other_target_bins"], **ann["target_bins"]}
    heights = {}
    for e, w in zip(ann["events"], case["windows"], strict=True):
        i, side, part = e["object"], e["side"], e["expected_part"]
        if i not in heights:
            heights[i] = src.watch_clearance(t, i)
        h = heights[i]
        pinch = Pinch(t, contacts, i, side, part, h)
        failed = e["outcome"] == "failed"
        acquire, a = pinch.acquire(e["close"], failed)
        release, c = pinch.release(e["release"], e["end"], failed)
        s = t.window(w["start"], w["end"])
        if failed:
            hold = dict(peak_clearance_mm=h[s].max(), max_failed_lift_mm=LIMITS["max_failed_lift_mm"],
                        longest_dual_ms=duration(pinch.dual[s], t.sub))
            b = ["lifted during a recorded miss"] if hold["peak_clearance_mm"] > LIMITS["max_failed_lift_mm"] else []
        else:
            hold, b = pinch.hold(e["carry"])
            hold["recorded_tcp_rise_proxy_mm"] = e.get("tcp_rise_mm")
            hold["recorded_gap_proxy_mm"] = e.get("gap_mm")
            if e.get("gap_mm") is not None and abs(hold["nominal_gap_median_mm"]-e["gap_mm"]) > 6.:
                b.append("nominal aperture outside recorded estimate")
            initial = max(0, (e["start"]-1)*t.sub)
            until = e["carry"][1]*t.sub+1
            height = h[initial:until]
            airborne = height-height[0] > LIMITS["min_clearance_mm"]
            supported = airborne & pinch.dual[initial:until]
            hold.update(pre_grasp_clearance_mm=height[0],
                        first_supported_lift_frame=first(supported, t.sub, initial),
                        first_clearance_rise_frame=first(airborne, t.sub, initial),
                        longest_supported_rise_ms=duration(supported, t.sub),
                        peak_rise_from_initial_mm=height.max()-height[0])
            if hold["longest_supported_rise_ms"] < LIMITS["min_airborne_ms"]:
                b.append("no sustained supported rise from the pre-grasp height")
            if hold["peak_clearance_mm"] <= 25.:
                b.append("insufficient clearance of the complete object")
            # If a second attempt is still expected, don't require the final bin.
            later = any(other["object"] == i and other["start"] > w["start"] for other in ann["events"])
            if later:
                release["support"] = "intermediate table transfer"
                # The yellow watch in 486 can rest on a second strap on the desk.
                if not -3. <= release["end_clearance_mm"] <= 10.:
                    c.append("intermediate object did not return to table height")
            else:
                target = bins[str(i)]
                inside = inside_bin(t.p, i, target)
                released = e["release"][1]*t.sub
                release.update(target_bin=target, support="moving bin, center and link containment proxy",
                               first_inside_after_open_frame=first(inside[released:], t.sub, released),
                               inside_at_window_end=inside[s.stop-1],
                               retained_last_third_second=inside[-10*t.sub-1:].mean())
                if not release["inside_at_window_end"]:
                    c.append("did not land in target bin")
                if release["retained_last_third_second"] < 1.:
                    c.append("not retained in target bin")
        errors = [f"{phase}: {msg}" for phase, checks in (("close", a), ("carry", b), ("release", c))
                  for msg in checks]
        first_failed = next((phase for phase, checks in (("close", a), ("carry", b), ("release", c))
                             if checks), None)
        m = dict(expected=e["outcome"], acquisition=acquire, carry=hold, release=release,
                 first_failed_phase=first_failed,
                 check_frame=e[first_failed][0] if first_failed else w["start"])
        yield row(w, e["evidence"], m, errors)


def suspension(t, item, contacts, peg, inside, start):
    # The solver can stop emitting contact reports for sleeping bodies. Preserve
    # a support witness only while the peg remains inside the handle aperture.
    disk, witnesses = contacts[item]
    ix = np.arange(len(inside))
    hit = np.zeros(len(ix), bool)
    hit[witnesses] = True
    history = np.maximum.accumulate(np.where(hit, ix, -1)) > np.maximum.accumulate(np.where(~inside, ix, -1))
    valid = inside & history & ~(t.impulses[:, item, 3:] > 1e-7).any(axis=1)
    valid[disk] = False
    return dict(assigned_peg=peg, first_handle_hit_frame=first(hit, t.sub),
                support_from_frame=start, fraction_supported=valid[start*t.sub:].mean())


def mugs(t, case, run):
    from v11 import hang

    log, supports = src.mug_logs(t, run)
    # Anchors are from the source-only review (ACCEPTANCE.md and evidence.py).
    # Match the gripper plateaus, not any particular candidate's event timing.
    grip = ((123, 140), (426, 440), (735, 744))
    release = ((227, 244), (574, 600), (913, 936))
    peg = (None, 1, 5)
    since = (245, 650, 949)
    with hang._modules():
        from common import mesh
        from threading05 import threading
        hs = [src.clearance(t.p[:, i], mesh(i)[0], t.plane) for i in range(3)]
        threaded = {i: threading(t.p, i)["threaded"][:, peg[i]-1] for i in (1, 2)}
    events = {i: Pinch(t, log, i, (1, 0, 1)[i], "post" if not i else "wall", h) for i, h in enumerate(hs)}
    for w in case["windows"]:
        i = hang.NAMES.index(w["object"])
        p = events[i]
        a, b = w["start"], w["end"]
        phase = w["id"].split("_")[1]
        s = t.window(a, b)
        failures = []
        m = {}
        if phase == "approach":
            m["first_unexpected_touch_frame"] = first(p.any[s], t.sub, s.start)
            if p.any[s].any():
                failures.append("early contact before approach ends")
        elif phase == "grasp":
            lo, hi = grip[i]
            m["acquisition"], failures = p.acquire((lo-3, lo))
            m["hold"], extra = p.hold((lo, hi), require_air=False)
            failures += extra
            m.update(clearance_frame=hi, clearance_at_anchor_mm=p.h[hi*t.sub], check_frame=lo)
            if m["clearance_at_anchor_mm"] <= LIMITS["min_clearance_mm"]:
                failures.append("object did not lift by recorded anchor")
        elif phase in ("carry", "thread"):
            m, failures = p.hold((a, b if i else 210))
            if not i:
                m.update(midpoint_clearance_mm=p.h[180*t.sub], late_clearance_mm=p.h[226*t.sub])
                if m["midpoint_clearance_mm"] <= 20 or m["late_clearance_mm"] > 20:
                    failures.append("rack did not lift and return to table height")
            elif m["min_clearance_mm"] <= LIMITS["min_clearance_mm"]:
                failures.append("insufficient clearance during transport")
            if phase == "thread":
                lo, hi = (573, 573) if i == 1 else (897, 907)
                m.update(assigned_peg=peg[i], threading_window=[lo, hi],
                         inside_fraction=threaded[i][lo*t.sub:hi*t.sub+1].mean())
                if m["inside_fraction"] < 1.:
                    failures.append("peg did not cross the correct handle aperture")
        else:
            m, failures = p.release(release[i], b)
            if not i:
                k = 345*t.sub
                pose = t.p[k, i]
                r = src.rotation(pose)
                yaw = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
                m.update(reference_frame=345, reference_xy_mm=[588., 312.], reference_yaw_deg=190.,
                         center_error_mm=np.linalg.norm(pose[:2]*1000-[588., 312.]),
                         yaw_error_deg=abs((yaw-190.+180) % 360-180))
                if m["center_error_mm"] > 20. or m["yaw_error_deg"] > 10. or abs(p.h[k]) > 2.:
                    failures.append("rack placement differs from overhead anchor")
            else:
                m.update(suspension(t, i, supports, peg[i], threaded[i], since[i]))
                if m["fraction_supported"] < 1. or (p.h[since[i]*t.sub:] <= 0).any():
                    failures.append("not independently suspended on assigned peg")
        yield row(w, "Registered 05 wrist, overhead and follower anchors. Hidden contact times are interval estimates.",
                  m, failures)


def switches(stroke, threshold, reset):
    """Reconstruct hysteresis from signed cap travel independently of the event file."""
    edges = {"events": [], "releases": []}
    for button in range(stroke.shape[1]):
        data = stroke[:, button]
        valid = np.flatnonzero((data >= threshold) | (data <= reset))
        down = (data[valid] >= threshold).astype(int)
        transitions = np.diff(np.r_[0, down])
        for name, direction in [("events", 1), ("releases", -1)]:
            edges[name].extend([int(k), button] for k in valid[transitions == direction])
    return {name: sorted(values) for name, values in edges.items()}


def presses(t, case, run):
    from scipy.signal import peak_widths
    from v11.press import packet
    anchors = load(packet(case["episode"])/"anchors.json")["windows"]
    ref = case["fixed"]
    axis = src.rotation(t.p[:, :3])[:, :, :, 2]
    travel = -1000*np.sum((t.p[:, 3:6, :3]-t.p[:, :3, :3])*axis, axis=2)
    edges = switches(travel, ref["threshold_mm"], ref["release_mm"])
    if edges != load(run/"switches.json"):
        raise ValueError("Switch log disagrees with reconstructed cap travel")
    with np.load(run/"substeps.npz", allow_pickle=False) as z:
        if not np.allclose(z["stroke"], travel, atol=1e-4, rtol=0):
            raise ValueError("Stroke log disagrees with cap pose")
    rows = []
    covered = np.zeros(len(t.p), bool)
    for w, anchor in zip(case["windows"], anchors, strict=True):
        k = w["button"]
        side = int(w["arm"] == "right")
        pad = t.first_pad+2*side
        s = t.window(w["start"], w["end"])
        covered[s] = True
        ix = np.arange(s.start, s.stop)
        contact = t.impulses[s, 3+k, pad:pad+2].sum(axis=1)
        hit = contact > 1e-6
        center = np.average(ix[hit]/t.sub, weights=contact[hit]) if hit.any() else None
        err = abs(center-w["peak_frame"]) if center is not None else None
        trig = [(a, j) for a, j in edges["events"] if s.start <= a < s.stop]
        rel = [(a, j) for a, j in edges["releases"] if s.start <= a < s.stop]
        vals = travel[s, k]
        touch = first(hit, t.sub, s.start)
        peak = w["peak_frame"]
        load_proxy = t.effort[peak, 7*side+1]-t.effort[peak, 7*side+2]
        tip = np.asarray(anchor["follower_tip_mm"])
        sim_offset = np.linalg.norm(t.p[peak*t.sub, 3+k, :2]*1000-tip[:2])
        other = t.impulses[s, 3:6, 6:10].copy()
        other[:, k, 2*side:2*side+2] = 0
        signal = t.effort[:, 7*side+1]-t.effort[:, 7*side+2]
        half = min(peak-w["start"], w["end"]-peak)
        width_ms = (float(peak_widths(signal, [peak], rel_height=.5, wlen=2*half+1)[0][0])*1000/30
                    if half > 0 else None)
        m = dict(recorded_tip_proxy_mm=tip, tip_to_cap_xy_mm=sim_offset,
                 load_half_width_proxy_ms=width_ms,
                 other_pad_or_button_impulse_Ns=other.sum(), peak_effort_frame=peak, effort_J2_minus_J3=load_proxy, fk_off_center_mm=w["off_center_mm"],
                 trigger_frames=[a/t.sub for a, _ in trig], release_frames=[a/t.sub for a, _ in rel],
                 first_contact_frame=touch, contact_center_frame=center, center_error_frames=err,
                 contact_ms=1000*hit.sum()/(30*t.sub), impulse_Ns=contact.sum(),
                 pad_impulse_Ns=t.impulses[s, 3+k, pad:pad+2].sum(axis=0),
                 peak_travel_mm=vals.max(), peak_travel_frame=ix[vals.argmax()]/t.sub,
                 travel_margin_mm=vals.max()-ref["threshold_mm"], max_travel_mm=ref["stroke_mm"],
                 trigger_mm=ref["threshold_mm"], release_mm=ref["release_mm"], end_travel_mm=vals[-1],
                 other_cap_peak_mm=np.delete(travel[s], k, axis=1).max(), max_center_error_frames=3.,
                 gap_error_mm=gap_audit(t, side, s))
        errors = []
        if other.max() > 1e-6:
            errors.append("off-target hand or cap contact")
        if center is None or err > m["max_center_error_frames"]:
            errors.append("wrong or mistimed pad contact")
        if [j for _, j in trig] != [k]:
            errors.append("missing, duplicate or wrong trigger")
        if [j for _, j in rel] != [k] or not trig or rel[0][0] <= trig[0][0] or abs(vals[-1]) > ref["release_mm"]:
            errors.append("missing, mistimed or incomplete reset")
        if trig and not hit[max(0, trig[0][0]-s.start-t.sub):trig[0][0]-s.start+1].any():
            errors.append("trigger without target contact in the preceding frame")
        if trig and (touch is None or touch > trig[0][0]/t.sub):
            errors.append("trigger preceded target contact")
        if vals.max() > ref["stroke_mm"]:
            errors.append("cap overtravel")
        if m["gap_error_mm"] > LIMITS["max_gap_error_mm"]:
            errors.append("recorded opening not followed")
        rows.append(row(w, "Real FK proximity and follower effort peak. Hardware switch readings unavailable.",
                        m, errors))
    for tick, _ in edges["events"]+edges["releases"]:
        if not covered[tick]:
            nearest = min(rows, key=lambda x: abs(x["metrics"]["peak_effort_frame"]-tick/t.sub))
            nearest["status"] = "fail"
            nearest["failed_checks"].append("switch outside registered windows")
            nearest["metrics"].setdefault("unexpected_switch_frames", []).append(tick/t.sub)
            nearest["reason"] = ", ".join(nearest["failed_checks"])
    return rows


def evaluate(task, ep, env, run):
    """Return all eligible interactions. Incomplete trace evidence never passes."""
    case = None
    try:
        run = Path(run)
        case = adapter(task).case(ep)
        t = src.trace(task, case, env, run)
        rows = list({5: mugs, 17: presses, 39: transfers}[task](t, case, run))
        if not rows or len(set(r["stage"] for r in rows)) != len(rows) or [r["stage"] for r in rows] != [w["id"] for w in case["windows"]]:
            raise ValueError("Missing or duplicate interaction window")
        return plain(dict(status="pass" if all(r["status"] == "pass" for r in rows) else "fail",
                          rows=rows, limits=LIMITS, hz=t.sub*30,
                          interpretation="Engineering interaction checks. No measured object forces or hidden contact normals."))
    except (OSError, ValueError, KeyError, ImportError, IndexError, AssertionError, TypeError) as exc:
        reason = f"Unavailable or inconsistent evidence ({type(exc).__name__}): {exc}"
        windows = case["windows"] if case else []
        return dict(status="unknown", rows=[dict(row(w, "Trace integrity", {}, []), status="unknown",
                    reason=reason) for w in windows], reason=reason)
