"""CRF-v3.1, an offline verifier for unmodified measured-follower replays.

Only the trusted trace extractor supplies strict.verified and initial readback.
A replay pass covers the observed contract. It cannot certify independent
physical fidelity when calibrated reference measurements are unavailable.
"""
from collections import defaultdict
from math import exp, fsum, log
from statistics import fmean

from experiments.metric import score as legacy
from v9 import metric as v2
from v9.metric import aggregate, check, finite, priority, rank, signature

VERSION = "CRF-v3.1"
PASS_AT = .80
WEIGHTS = dict(geometry=.10, initial=.10, contact=.20, motion=.20,
               dynamics=.20, physical=.15, goal=.05)
RULES = dict(
    version=VERSION, weights=WEIGHTS, pass_at=PASS_AT,
    aggregation=v2.RULES["aggregation"], tail_fraction=v2.RULES["tail_fraction"],
    critical_weight=v2.RULES["critical_weight"],
    initial_position_mm=2., initial_rotation_deg=2., registered_initial_factor=.95,
    no_initial_cap=.75, unverified_physical_cap=.90,
    press_drift_mm=3., press_tilt_deg=4.,
    missed_trigger_cap=.49, missed_grasp_cap=.49, interaction_cap=.69,
    geometric_floor=1e-6, residual_power=4,
    max_robot_position_error_mm=.01, max_robot_rotation_error_deg=.005,
    policy="Require verified measured follower commands. Use quartic residuals and "
           "v2 stage priorities and lower-tail pooling. Pool response and protection "
           "equally for motion. Renormalize available weights in the geometric mean. "
           "Floor zero credits for provisional ranking only. Scale by the tightest "
           "interaction factor, then apply evidence and press ceilings. "
           "Invalid trials score zero. Acceptance covers observed replay evidence only."
)


def quartic(distance):
    """Half credit at one tolerance. Multiplication avoids power overflow."""
    square = distance * distance
    return 1. / (1. + square * square)


def continuous(p):
    """Validate provenance and keep v2's one-sided engineering limits."""
    _, ok = v2.continuous(p)
    if p["value"] is None:
        return 0., False
    delta = p["value"] - p["target"]
    error = {"abs": abs(delta), "max": max(0., delta), "min": max(0., -delta)}
    return quartic(error[p["kind"]] / p["tol"]), ok


def rule_credit(rule):
    if rule["error"] is None or rule["kind"] == "exact":
        return rule["credit"]
    q = quartic(rule["error"] / rule["tol"])
    if "direction_credit" in rule:
        angle = rule["direction_deg"]
        q = .7*q + .3*(0. if angle is None else quartic(angle / rule["angle_tol_deg"]))
    if rule["group"] == "protection" and rule["kind"] == "max" and rule["target"] > 0:
        q = min(q, quartic(max(0., rule["observed"]) / rule["target"]))
    return q


def _proof(obs, case):
    """Check internal consistency of the upstream trace receipt without reading files."""
    proof = obs.get("strict")
    if not isinstance(proof, dict) or proof.get("verified") is not True:
        return False
    task = case["task"]
    frames, ep = proof.get("frames"), proof.get("episode")
    if task not in (17, 39, 5) or type(frames) is not int or frames < 2 or type(ep) is not int:
        return False
    spec, fixed = obs["spec"], case.get("fixed", {})
    sub = 16 if task == 5 else 8
    expected = dict(source="observation.state", episode=case.get("episode"), hz=30*sub,
                    substeps=(frames-1)*sub, hold_frames=0, interpolation="linear joint space",
                    dynamic_object_bodies={17: 8, 39: 35, 5: 3}[task])
    if any(type(proof.get(k)) is not type(v) or proof[k] != v for k, v in expected.items()):
        return False
    for key in ("obs_sha256", "commands_sha256", "state_sha256"):
        value = proof.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            return False
    if (case.get("stream") != "strict-state" or spec["case"] != f"{task:02d}-{ep}" or
            spec.get("frames", frames) != frames or fixed.get("source_frames", frames) != frames or
            proof["commands_sha256"] != obs.get("command_sha256") or
            any(d.get("obs_sha256", proof["obs_sha256"]) != proof["obs_sha256"] for d in (case, spec))):
        return False
    mm = RULES["max_robot_position_error_mm"]
    limits = dict(max_joint_error_rad=0., max_grip_error=0., max_tcp_error_mm=mm,
                  max_driver_error_mm=mm, max_pad_error_mm=mm,
                  max_rotation_deg=RULES["max_robot_rotation_error_deg"])
    return all(finite(proof.get(k)) and 0 <= proof[k] <= limit for k, limit in limits.items())


def _initial(obs, failed, caps):
    record = obs.get("initial") or {}
    if record.get("verified") is not True:
        caps["unverified_initial"] = RULES["no_initial_cap"]
        return None, dict(status="unverified", coverage=0., independent=False)
    pos, rot = record.get("position_max_mm"), record.get("rotation_max_deg")
    check(all(finite(v) and v >= 0 for v in (pos, rot)) and record.get("source"),
          "Incomplete initial readback")
    ratio = max(pos / RULES["initial_position_mm"], rot / RULES["initial_rotation_deg"])
    if ratio > 1:
        failed.append("initial/readback")
    independent = record.get("independent") is True
    q = quartic(ratio) * (1. if independent else RULES["registered_initial_factor"])
    return q, dict(status="independent" if independent else "registered", coverage=1.,
                   independent=independent, source=record["source"],
                   position_max_mm=pos, rotation_max_deg=rot)


def _physical(obs, failed, caps):
    """Use only pre-registered independent labels, never fitted parameters or priors.

    A reference is a list of measured scalar labels in spec.physical_reference.
    Each label uses id, target, tol, unit and source. No current task has any.
    The verifier supplies the corresponding measurements in data.physical.
    """
    labels = obs["spec"].get("physical_reference", [])
    values = obs["data"].get("physical", {})
    credits = {}
    seen = set()
    for label in labels:
        key = label["id"]
        check(key and key not in seen and label.get("independent") is True and
              label.get("verified") is True and label.get("source") and label.get("unit")
              and finite(label["target"]) and finite(label["tol"]) and label["tol"] > 0,
              "Invalid physical reference")
        seen.add(key)
        if values.get(key) is not None:
            check(finite(values[key]), "Nonfinite physical observation")
            distance = abs(values[key] - label["target"]) / label["tol"]
            credits[key] = quartic(distance)
            if distance > 1:
                failed.append("physical/" + key)
    complete = bool(labels) and len(credits) == len(labels)
    if not complete:
        caps["unverified_physical"] = RULES["unverified_physical_cap"]
    detail = dict(status="verified" if complete else "partial" if credits else "unverified",
                  independent=complete, coverage=len(credits)/len(labels) if labels else 0.,
                  observed=len(credits), expected=len(labels), credits=credits,
                  missing=sorted(seen.difference(credits)))
    return (aggregate((v, 1.) for v in credits.values()) if credits else None), detail


def _absent_witnesses(obs, task, stages):
    """Only observed non-events explain an undefined conditional measurement."""
    keys = set()
    if task == 39:
        for name, stage in stages.items():
            if stage["observed"] is None:
                continue
            dual = obs["data"]["values"].get(name + "_dual_part_fraction")
            if stage["observed"] == [] or dual == 0:
                keys.update((name + "_surface_p95_mm", "dynamics/" + name + "_surface_error",
                             "dynamics/" + name + "_opposed_normals"))
    if task == 5:
        diag = obs.get("diagnostics", {})
        if diag.get("rack", {}).get("onset_observed") is False:
            keys.add("dynamics/rack_onset")
        for i, observed in enumerate(diag.get("white_mug", {}).get("peak_observed", []), 1):
            if observed is False:
                keys.add(f"dynamics/swing_peak_{i}")
    return keys


def _critical(task, failed, stages, caps):
    critical = []
    for key in failed:
        if key.endswith("_triggers"):
            caps["missed_trigger"] = RULES["missed_trigger_cap"]
        elif (task == 39 and key.endswith(("_leaves_table", "_dual_part_fraction",
                "_opposed_fraction", "_two_pad_duty", "_opposed_normals", "_lift"))) or (
                task == 5 and key.endswith(("_grasp_valid", "_pinch_fraction", "_grasp"))):
            caps["missed_grasp"] = RULES["missed_grasp_cap"]
        elif key.startswith("contact/") or any(key.startswith(name + "_") for name in stages):
            caps["failed_interaction"] = RULES["interaction_cap"]
        else:
            continue
        critical.append(key)
    return critical


def evaluate(obs, case):
    """Recompute both baselines on identical observations, leaving inputs unchanged."""
    spec, data = obs["spec"], obs["data"]
    old = v2.evaluate(obs, case)
    base = legacy(spec, data)
    stages = old["stages"]
    task = case["task"]
    caps = {}
    strict = _proof(obs, case)
    invalid = list(old["invalid"])
    if not strict:
        invalid.append("strict/unverified_commands")

    absent = _absent_witnesses(obs, task, stages)
    conditional = [k for k in old["missing"] if k in absent]
    missing = [k for k in old["missing"] if k not in absent]
    source = [k for k in old["failed"] if k in ("unsupported_instruction", "instruction_sequence")]
    failed = [k for k in old["failed"] if k not in source and k not in missing]
    failed.extend(conditional)

    groups = defaultdict(list)
    for rule in base["rules"]:
        groups[rule["group"]].append((rule_credit(rule), 1.))
    dyn = []
    for stage in base["stages"]:
        name = stage["id"]
        row = stages[name]
        tol = stage["tol_frames"]
        matches = stage["contact"]["matches"]
        timing = fmean(quartic(abs(m[3])/tol) for m in matches) if matches and tol else 1.
        row["contact"] = stage["contact"]["f1"] * timing
        row["response"] = aggregate(groups[name])
        row["interaction"] = row["contact"] * row["response"]
        for probe in row["probes"]:
            probe["credit"], probe["within"] = continuous(probe)
        if row["probes"]:
            row["dynamics"] = aggregate((p["credit"], 1.) for p in row["probes"])
            dyn.append((row["dynamics"], row["weight"]))

    initial, initial_detail = _initial(obs, failed, caps)
    physical, physical_detail = _physical(obs, failed, caps)
    contact = aggregate((r["contact"], r["weight"]) for r in stages.values())
    response = aggregate((r["response"], r["weight"]) for r in stages.values())
    protection = aggregate(groups["protection"])
    parts = dict(geometry=aggregate(groups["assets"]), initial=initial, contact=contact,
                 motion=(response + protection)/2, dynamics=aggregate(dyn),
                 physical=physical, goal=aggregate(groups["goal"]))
    coverage = fsum(WEIGHTS[k] for k, v in parts.items() if v is not None)
    weights = {k: (WEIGHTS[k]/coverage if v is not None else 0.) for k, v in parts.items()}
    raw = exp(fsum(weights[k]*log(max(q, RULES["geometric_floor"]))
                       for k, q in parts.items() if q is not None))

    critical = _critical(task, failed, stages, caps)
    interaction_limit = min(caps.get(k, 1.) for k in
                            ("missed_trigger", "missed_grasp", "failed_interaction"))
    if task == 17:
        values = data["values"]
        ratios = []
        for key, limit in (("max_base_drift_mm", RULES["press_drift_mm"]),
                           ("max_tilt_deg", RULES["press_tilt_deg"])):
            x = values.get(key)
            if x is None:
                missing.append(key)
                continue
            check(finite(x) and x >= 0, "Invalid press stability measurement")
            ratios.append(x/limit)
            if x > limit:
                failed.append(key)
                critical.append(key)
        if len(ratios) == 2:
            caps["press_stability"] = quartic(max(ratios))
    if invalid or missing:
        caps["invalid"] = 0.
    total = min([raw * interaction_limit, *caps.values()])
    passed = not (invalid or missing or failed or source) and total >= PASS_AT
    return dict(old, version=VERSION, score=total, uncapped_score=raw,
                legacy_score=old["legacy_score"]/100., v2_score=old["score"]/100., v2_status=old["status"], v2_accepted=old["accepted"],
                weights=WEIGHTS, effective_weights=weights, coverage=coverage, parts=parts,
                status="invalid" if invalid or missing else "pass" if passed else "provisional",
                accepted=passed, strict_verified=strict, initial_validation=initial_detail,
                strict=obs.get("strict"), initial=obs.get("initial"),
                physical_validation=physical_detail, source_issues=source, caps=caps,
                failed=list(dict.fromkeys(failed)), critical_failures=list(dict.fromkeys(critical)),
                invalid=invalid, missing=list(dict.fromkeys(missing)), conditional_missing=conditional,
                response=response, protection=protection,
                diagnostics=obs.get("diagnostics", data.get("diagnostics", {})))
