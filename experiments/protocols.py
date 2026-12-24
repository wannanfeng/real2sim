"""Development protocols. Construct these from references before evaluating a candidate."""
from .metric import VERSION, DEFAULT

SDK = "SE3 Labs 0.0.4 mesh in rest coordinates"
GUARD = "Engineering guard, not a real measurement"
VISION = "Calibrated overhead estimate, task 20 real.json (occlusion possible)"
PRESS = "Task parameters and wrist evidence; switch travel is a simulator proxy"
ARM = "Wrist and overhead video plus follower opening, frame window only"
CUTS = [84, 124, 160, 206, 255, 294]
NAMES = ("left", "middle", "confirm")
# Frame windows for positive or negative binary contact probes, not timestamps.
PROBES = {
    "drag": (181, 183, ["L-strip"]),
    "acquire": (278, 285, ["R-adapter"]),
    "turn": (339, 341, ["L-strip", "R-adapter"]),
    "transfer": (469, 474, ["L-adapter", "R-adapter"]),
    "seat": (594, 623, ["L-adapter", "adapter-strip"]),
    "withdraw": (662, 668, []),
}


def rule(key, target, source=GUARD, kind="exact", tol=None, **more):
    return dict(id=key, target=target, source=source, kind=kind, tol=tol, **more)


def base(case):
    return dict(version=VERSION, case=case, weights=DEFAULT.copy(), pass_at=80.,
                assets=[rule(x, True, gate=True) for x in
                        ("dynamic_bodies", "active_colliders", "joint_topology", "static_table")],
                stages=[], protection=[], goal=[])


def press(windows, case="17-170", frames=310, cuts=None):
    s = base(case)
    cuts = CUTS if cuts is None else cuts
    if (not case.startswith("17-") or len(cuts) != len(windows)+1 or
            not 1 <= cuts[0] < cuts[-1] <= frames or any(b<=a for a,b in zip(cuts,cuts[1:]))):
        raise ValueError("Expected increasing cuts enclosing all press windows")
    s["frames"] = frames
    for i in range(6):
        dims = [88.3, 88.2, 25.2] if i < 3 else [70.5, 71.1, 15.5]
        s["assets"].append(rule(f"body_{i}_extent_mm", dims, SDK, "vector", .5, require=True))
    s["assets"].extend(rule(f"slider_{i}_mm", 5.5, GUARD, "abs", .1, require=True)
                       for i in range(3))
    sequence = [e["button"] for e in windows]
    if case == "17-170" and sequence != [1, 1, 2, 0, 2]:
        raise ValueError("Unexpected reference for episode 170")
    for i, (lo, hi, w) in enumerate(zip(cuts, cuts[1:], windows), 1):
        label = f"press_{i}"
        pair = "LR"[w["side"]] + "-" + NAMES[w["button"]]
        s["stages"].append(dict(id=label, window=[lo, hi-1], tol_frames=3,
            events=[[pair, w["peak_frame"]]], source="Wrist contact and follower effort peak proxy",
            response=[rule(label+"_triggers", [w["button"]], PRESS, require=True)]))
        s["protection"].append(rule(label+"_other_stroke_mm", .8, GUARD, "max", .8, require=True))
    s["protection"] += [rule("max_base_drift_mm", 3., GUARD, "max", 3., require=True),
                        rule("max_digit_drift_mm", 1., GUARD, "max", 1., require=True),
                        rule("max_tilt_deg", 4., GUARD, "max", 4., require=True),
                        rule("outside_pad_events", 0, require=True)]
    s["goal"] = [rule("sequence", sequence, PRESS, require=True),
                 rule("reset_after_each", True, require=True)]
    return s


def wire(anchors):
    s = base("20-238")
    s["assets"] += [rule("socket_walls", 48, gate=True),
                    rule("slot_entries_mm_ok", True, SDK, gate=True),
                    rule("leaves", 24, require=True), rule("seat_plane", True, gate=True)]
    for side in (-1, 1):
        s["assets"].append(rule(f"blade_{side}_mm", [1.5, 6., 15.6], SDK, "vector", .05, gate=True))
    def motion(name, start, end):
        a = anchors["strip"][str(start)]
        b = anchors["strip"][str(end)]
        delta = [y-x for x, y in zip(a[:2], b[:2])]
        return [rule(name+"_delta_mm", delta, VISION, "motion", 25., noise=8.,
                     angle_tol_deg=20., frames=[start, end]),
                rule(name+"_yaw_deg", b[2], VISION, "angle", 7., frame=end),
                rule(name+"_plug_xy_mm", anchors["terminal"][str(end)][:2],
                     VISION, "vector", 35., frame=end)]
    responses = {
        "drag": motion("drag", 0, 252),
        "acquire": [rule("lift_min_mm", 120., ARM, "min", 30., require=True),
                    rule("lift_max_mm", 350., ARM, "max", 30., require=True)],
        "turn": motion("turn", 252, 415),
        "transfer": [rule("left_holds_after", True, ARM, require=True),
                     rule("post_transfer_tilt_deg", 26., ARM, "max", 15., require=True)],
        "seat": motion("seat", 415, 693),
        "withdraw": [rule("seated_through_end", True, GUARD, require=True),
                     rule("insertion_integrity", True, "Substep yaw, blade fit, retention, overlap and contact guards", require=True)],
    }
    for name, (lo, hi, pairs) in PROBES.items():
        s["stages"].append(dict(id=name, window=[lo, hi], tol_frames=0,
            events=[[k, (lo+hi)/2] for k in pairs], response=responses[name],
            source=ARM+"; plate contact inferred from insertion, not force sensing"))
    s["protection"] = [rule("before_drift_mm", 8., GUARD, "max", 8., require=True),
                       rule("unwanted_arm_hits", False, require=True),
                       rule("end_speed_mm_s", 4., GUARD, "max", 4., require=True),
                       rule("peak_cable_gap_mm", 2., GUARD, "max", 2., require=True)]
    s["goal"] = [rule("outlet", 3, ARM, require=True),
                 rule("end_tilt_deg", 4., GUARD, "max", 4., require=True),
                 rule("end_strip_xy_mm", anchors["strip"]["693"][:2], VISION,
                      "vector", 25., require=True)]
    return s
