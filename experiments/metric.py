"""Contact-Response Fidelity v1. Pure scoring: no simulator, API, or model calls."""
from collections import defaultdict
from math import acos, degrees, dist, fsum, hypot, isfinite
from statistics import fmean

VERSION = "CRF-v1"
DEFAULT = dict(assets=.20, interaction=.55, protection=.15, goal=.10)


def number(x):
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError(f"Expected a finite number, got {x!r}")
    return float(x)


def quality(error, tolerance):
    if number(tolerance) <= 0:
        raise ValueError("A half-credit tolerance must be positive")
    r = number(error) / tolerance
    return 1 / (1 + r * r)


def response(rule, value):
    target, kind = rule["target"], rule["kind"]
    if kind == "exact":
        ok = type(value) is type(target) and value == target
        return dict(error=int(not ok), credit=float(ok), within=ok)
    tol = rule["tol"]
    detail = {}
    if kind in ("vector", "motion"):
        a, b = [number(x) for x in target], [number(x) for x in value]
        if len(a) not in (1, 2, 3) or len(a) != len(b):
            raise ValueError("Incompatible vector dimensions")
        err = dist(a, b)
        if kind == "motion":
            noise = number(rule["noise"])
            if noise < 0:
                raise ValueError("Noise floor cannot be negative")
            detail.update(reference_length=hypot(*a), observed_length=hypot(*b))
            if hypot(*a) > noise:
                angle = None
                if hypot(*b) > noise:
                    cos = fsum(x*y for x, y in zip(a, b)) / hypot(*a) / hypot(*b)
                    angle = degrees(acos(min(1., max(-1., cos))))
                direction = quality(angle, rule["angle_tol_deg"]) if angle is not None else 0.
                detail.update(direction_deg=angle, direction_credit=direction)
    else:
        delta = number(value) - number(target)
        err = {"abs": abs(delta), "angle": abs((delta+180) % 360-180),
               "max": max(0., delta), "min": max(0., -delta)}[kind]
    credit = quality(err, tol)
    within = err <= tol if kind not in ("min", "max") else err == 0
    if "direction_credit" in detail:
        detail["vector_credit"] = credit
        credit = .7*credit + .3*detail["direction_credit"]
        within &= detail["direction_credit"] >= .5
    return dict(error=err, credit=credit, within=within, **detail)


def contacts(expected, observed, tolerance, window):
    """Maximum one-to-one time matches on each labelled pair. Empty != unknown."""
    if not isinstance(expected, list) or not isinstance(observed, list):
        raise ValueError("Expected contact event lists")
    if number(tolerance) < 0:
        raise ValueError("Negative event tolerance")
    groups = defaultdict(lambda: ([], []))
    for side, items in enumerate((expected, observed)):
        for pair, frame in items:
            if not isinstance(pair, str) or not pair or not window[0] <= number(frame) <= window[1]:
                raise ValueError("Missing pair label or event outside its stage")
            groups[pair][side].append(frame)
    matched = []
    for pair, (real, sim) in sorted(groups.items()):
        real.sort()
        sim.sort()
        i = j = 0
        while i < len(real) and j < len(sim):
            if sim[j] < real[i]-tolerance:
                j += 1
            elif sim[j] > real[i]+tolerance:
                i += 1
            else:
                matched.append([pair, real[i], sim[j], sim[j]-real[i]])
                i, j = i+1, j+1
    total = len(expected)+len(observed)
    f1 = 2*len(matched)/total if total else 1.
    timing = fmean(quality(abs(m[3]), tolerance) for m in matched) if matched and tolerance else 1.
    return dict(credit=f1*timing, f1=f1, timing=timing, matches=matched,
                false_positive=len(observed)-len(matched), missed=len(expected)-len(matched))


def score(spec, data):
    if spec["version"] != VERSION or data["case"] != spec["case"]:
        raise ValueError("Reference and observation version/case mismatch")
    weights = spec["weights"]
    if (weights.keys() != DEFAULT.keys() or any(number(x) <= 0 for x in weights.values())
            or abs(fsum(weights.values())-1.) > 1e-9):
        raise ValueError("Declare four positive weights summing to one")
    threshold = number(spec["pass_at"])
    if not 0 < threshold <= 100:
        raise ValueError("Invalid threshold")
    measured = data["values"]
    missing, failed, invalid, rows, stages = [], [], [], [], []
    def group(name, rules):
        if not rules:
            raise ValueError(f"Empty rule group {name}")
        results = []
        for rule in rules:
            key = rule["id"]
            value = measured.get(key)
            if value is None:
                missing.append(key)
                result = dict(credit=0., within=False, error=None)
            else:
                result = response(rule, value)
            if not result["within"]:
                if rule.get("gate"):
                    invalid.append(key)
                if rule.get("require"):
                    failed.append(key)
            rows.append(dict(group=name, **rule, observed=value, **result))
            results.append(result["credit"])
        return fmean(results)

    parts = {name: group(name, spec[name]) for name in ("assets", "protection", "goal")}
    for s in spec["stages"]:
        name = s["id"]
        real, sim = s["events"], data["events"].get(name)
        if sim is None:
            missing.append(f"contact/{name}")
            c = dict(credit=0., f1=0., timing=None, matches=[], false_positive=None, missed=None)
        else:
            c = contacts(real, sim, s["tol_frames"], s["window"])
        if s.get("require_contact", True) and c["f1"] != 1:
            failed.append(f"contact/{name}")
        r = group(name, s["response"])
        stages.append(dict(id=name, reference=real, observed=sim, window=s["window"],
                           source=s["source"], tol_frames=s["tol_frames"], contact=c,
                           response=r, interaction=c["credit"]*r))
    if len(set(x["id"] for x in stages)) != len(stages) or not stages:
        raise ValueError("Declare uniquely named contact stages")
    if len(set(x["id"] for x in rows)) != len(rows):
        raise ValueError("Each rule needs a unique id")
    if set(data["events"]).difference(s["id"] for s in stages):
        raise ValueError("Unexpected contact stage")
    parts["interaction"] = fmean(x["interaction"] for x in stages)
    total = 0. if invalid else 100 * fsum(weights[k]*v for k, v in parts.items())
    accepted = not (invalid or failed or missing) and total >= threshold
    return dict(version=VERSION, case=spec["case"], weights=weights, score=total,
                parts=parts, contact_f1=fmean(s["contact"]["f1"] for s in stages),
                response=fmean(s["response"] for s in stages), pass_at=threshold,
                accepted=accepted, coverage=1-len(missing)/(len(rows)+len(stages)),
                missing=missing, failed=failed, invalid=invalid, stages=stages, rules=rows,
                diagnostics=data.get("diagnostics", {}))
