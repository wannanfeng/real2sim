"""Public parameter contract. This module has no dependencies on verification labels."""
import math
import json

BOUNDS = {
    "17-170": dict(stiffness=[150., 5000.], damping=[.5, 30.], base_mu=[.1, 2.],
                   cap_mu=[.1, 2.], base_mass=[.04, .4], cap_mass=[.01, .07]),
    "20-238": dict(angular_stiffness=[.05, 1.5], angular_damping=[.00001, .005],
                   strip_mu=[.1, 2.], strip_mass=[.1, .6], wire_mu=[.1, 2.],
                   adapter_mu=[.1, 2.], adapter_mass=[.01, .12]),
}
SHIFT = {"17-170": ["left", "middle", "confirm", "one", "two"],
         "20-238": ["adapter", "strip_and_lead"]}


def valid(x, lo, hi):
    return type(x) in (float, int) and math.isfinite(x) and lo <= x <= hi


def check(case, obj):
    if not isinstance(obj, dict) or set(obj) != {"params", "offsets_mm"}:
        raise ValueError("Return exactly two dictionaries: params and offsets_mm")
    params, offsets = obj["params"], obj["offsets_mm"]
    if not isinstance(params, dict) or not isinstance(offsets, dict):
        raise ValueError("Expected dictionaries")
    for k, v in params.items():
        if k not in BOUNDS[case] or not valid(v, *BOUNDS[case][k]):
            raise ValueError(f"Parameter {k!r} is unknown or outside bounds")
    for k, v in offsets.items():
        if (k not in SHIFT[case] or not isinstance(v, list) or len(v) != 2
                or any(not valid(a, -25., 25.) for a in v)):
            raise ValueError(f"Expected an allowed xy offset of at most 25 mm per axis for {k!r}")
    return obj


def apply(case, obj, settings, layout):
    check(case, obj)
    settings.update(obj["params"])
    for k, (dx, dy) in obj["offsets_mm"].items():
        if case == "17-170":
            points = [layout[SHIFT[case].index(k)]]
        elif k == "strip_and_lead":
            points = [layout["strip"], layout["plug"], *layout["wire"]]
        else:
            points = [layout["adapter"]]
        for point in points:
            point[0] += dx
            point[1] += dy


def probe(case, obj, defaults):
    check(case, obj)
    x = dict(defaults, **obj["params"])
    stats = dict(peak_shift_mm=max((math.hypot(*v) for v in obj["offsets_mm"].values()), default=0.))
    if case == "17-170":
        stats.update(cap_spring_hz=math.sqrt(x["stiffness"]/x["cap_mass"])/(2*math.pi),
                     isolated_damping_ratio=x["damping"]/(2*math.sqrt(x["stiffness"]*x["cap_mass"])),
                     base_slide_force_N=x["base_mass"]*9.81*x["base_mu"])
    else:
        stats.update(strip_slide_force_N=x["strip_mass"]*9.81*x["strip_mu"],
                     isolated_bend_torque_at_10_deg=x["angular_stiffness"]*math.radians(10))
    return stats


if __name__ == "__main__":
    from pathlib import Path
    packet = json.loads(Path("input.json").read_text())
    candidate = json.loads(Path("candidate.json").read_text())
    print(json.dumps(probe(packet["case"], candidate, packet["nominal"]), indent=2))
