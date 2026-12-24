"""Experiment controller. Generation never receives the private scoring bundle."""
import os
import re
import subprocess
import sys
import time

from . import harness
from .candidate import check
from .io import ROOT, EXAMPLES, sha, load, write, digest
from .metric import score

CASES = {"17-170": ("real2sim", "press17_170"), "20-238": ("wire20b", "wire20b_238")}
ROLES = dict(raw="direct", measured="measured", adapted="replay", stiffer="replay", skip="skip")


def spec(case):
    return load(EXAMPLES/case/"reference.json")


def validate(plan):
    if set(plan) != {"cases", "conditions", "repeats", "budget", "model"}:
        raise ValueError("Expected cases, conditions, repeats, budget and model")
    cases, modes, budget = plan["cases"], plan["conditions"], plan["budget"]
    if (not isinstance(cases, list) or not cases or len(set(cases)) != len(cases)
            or not set(cases).issubset(CASES)):
        raise ValueError("Invalid or repeated case")
    if not isinstance(modes, list) or not modes:
        raise ValueError("No conditions")
    if set(budget) != {"calls", "wall_s", "tokens"}:
        raise ValueError("Invalid budget")
    if any(type(x) is not int or x < 1 for x in [plan["repeats"], *budget.values()]):
        raise ValueError("Budget and repeats must be positive integers")
    names = set()
    for m in modes:
        name = m["name"]
        if not re.fullmatch("[a-z][a-z0-9_-]{0,48}", name) or name in names:
            raise ValueError(f"Invalid or duplicate name {name!r}")
        names.add(name)
        keys = {"backend", "name", "control"}
        if m["control"] not in ROLES.values():
            raise ValueError("Unknown control stream")
        if m["backend"] == "fixed":
            if set(m) != keys | {"candidates"} or set(m["candidates"]) != set(cases):
                raise ValueError("Declare one fixed candidate per case")
            for case in cases:
                check(case, m["candidates"][case])
        elif m["backend"] == "codex":
            opts = {"skill", "tools", "stop_when_valid"}
            if (set(m) != keys | opts | {"rounds"} or any(type(m[k]) is not bool for k in opts)
                    or type(m["rounds"]) is not int or not 1 <= m["rounds"] <= budget["calls"]
                    or not isinstance(plan["model"], str) or not plan["model"].strip()):
                raise ValueError("Invalid Codex model, options or call budget")
        else:
            raise ValueError("Unsupported backend")


def matrix(plan):
    for case in plan["cases"]:
        for i in range(1, plan["repeats"]+1):
            for m in plan["conditions"]:
                yield dict(id=f"{case}-{m['name']}-{i:03d}", case=case, repeat=i, condition=m)


def obs(case, preview=False):
    path = ROOT/"outputs"/CASES[case][1]/"work/obs.npz"
    if preview and not path.exists():
        return ROOT/"examples/press17/obs.npz" if case == "17-170" else EXAMPLES/"wire20.npz"
    return path


def trusted(plan, prepare=False):
    # Freeze references, adapter sources, robot observations and effective source assets.
    paths = [ROOT/"experiment.py", *sorted((ROOT/"experiments").glob("*.py")),
             ROOT/"experiments/public_skill.md", ROOT/"experiments/physics_priors.json"]
    for case in plan["cases"]:
        paths += [EXAMPLES/case/"reference.json", obs(case, prepare), EXAMPLES/"asset_pins.json"]
        for folder in {"real2sim", CASES[case][0]}:
            paths.extend(p for p in (ROOT/"scripts"/folder).iterdir()
                         if p.suffix in (".py", ".json", ".npz"))
        known = load(EXAMPLES/case/"adapted.json")["diagnostics"]["obs_sha256"]
        allowed = {known}
        pin = "portable_press_obs_sha256" if case == "17-170" else "portable_wire_obs_sha256"
        allowed.add(load(EXAMPLES/"asset_pins.json")[pin])
        if sha(obs(case, prepare)) not in allowed:
            raise ValueError(f"Wrong observation input for {case}")
    if not prepare:
        pins = load(EXAMPLES/"asset_pins.json")
        assets = {ROOT/"assets/i2rt"/k: x for k, x in pins["model"].items()}
        assets[ROOT/"assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl"] = pins["wheel_sha256"]
        for path, pin in assets.items():
            if sha(path) != pin:
                raise ValueError(f"Asset mismatch: {path.name}")
        paths += list(assets)
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def generate(plan, out, allow_codex=False, prepare=False):
    validate(plan)
    agents = any(m["backend"] == "codex" for m in plan["conditions"])
    if agents and not (prepare or allow_codex):
        raise ValueError("Codex calls require --allow-codex. Use prepare for an offline preview.")
    inventory = trusted(plan, prepare)
    version = None
    if agents and not prepare:
        version = subprocess.check_output(["codex", "--version"], text=True, timeout=15).strip()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    pre = dict(plan=plan, inventory=inventory, codex_cli=version, preview=prepare,
               split="development", python=sys.version)
    write(out/"protocol.json", pre)
    pre_sha = sha(out/"protocol.json")
    records = []
    for job in matrix(plan):
        case, key = job["case"], job["id"]
        folder = out/"jobs"/key
        src = ROOT/"scripts"/CASES[case][0]
        inputs = harness.stage(folder/"public", job, load(src/"world.json"),
                               load(src/"layout.json"), obs(case, prepare))
        print("Prepared" if prepare else "Generating", key, flush=True)
        if prepare:
            continue
        start = time.monotonic()
        try:
            value, calls, error = harness.generate(folder, job, plan["budget"], plan["model"])
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            value, calls, error = None, [], f"generation_error: {e}"[:300]
        if value is not None:
            write(folder/"frozen.json", value)
        records.append(dict(id=key, inputs=inputs, calls=calls, error=error,
                            generation_s=time.monotonic()-start,
                            frozen_sha256=sha(folder/"frozen.json") if value is not None else None))
    if not prepare:
        if sha(out/"protocol.json") != pre_sha or trusted(plan) != inventory:
            raise ValueError("Protocol or trusted inputs changed during generation")
        write(out/"freeze.json", dict(protocol_sha256=pre_sha, records=records))
        receipt = sha(out/"freeze.json")
        (out/"freeze.sha256").write_text(receipt+"\n")
        print("Frozen", receipt, flush=True)


def unfreeze(out, expected=None):
    receipt = sha(out/"freeze.json")
    if (out/"freeze.sha256").read_text().strip() != receipt or (expected and receipt != expected):
        raise ValueError("Invalid freeze receipt")
    frozen = load(out/"freeze.json")
    if sha(out/"protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("Protocol changed after freeze")
    pre = load(out/"protocol.json")
    plan = pre["plan"]
    validate(plan)
    if pre["preview"] or trusted(plan) != pre["inventory"]:
        raise ValueError("Trusted inputs differ from the pre-generation snapshot")
    jobs = list(matrix(plan))
    if [j["id"] for j in jobs] != [r["id"] for r in frozen["records"]]:
        raise ValueError("Incomplete or reordered experiment")
    for job, rec in zip(jobs, frozen["records"]):
        folder = out/"jobs"/job["id"]
        if rec["inputs"] != {p.name: sha(p) for p in (folder/"public").iterdir()}:
            raise ValueError("Public packet changed")
        if not rec["error"]:
            path = folder/"frozen.json"
            if path.is_symlink() or sha(path) != rec["frozen_sha256"]:
                raise ValueError("Frozen candidate changed")
            job["candidate"] = check(job["case"], load(path))
        job["record"] = rec
    return pre, jobs, receipt


def evaluate(job, data, failure=None):
    rec = job.get("record", {})
    calls = rec.get("calls", [])
    m = job["condition"]
    result = dict(id=job["id"], case=job["case"], condition=m["name"],
                  control=m["control"], backend=m["backend"], repeat=job["repeat"],
                  seconds=rec.get("generation_s"), calls=len(calls),
                  tool_events=sum(c["tool_events"] for c in calls),
                  tokens=sum(c["tokens"] for c in calls) if calls and all(
                      c["usage_known"] for c in calls) else None,
                  error=failure, accepted=False, score=0., coverage=0.)
    if not failure:
        if data["case"] != job["case"]:
            raise ValueError("Case substitution")
        result.update(score(spec(job["case"]), data))
        result["evidence_digest"] = digest(data)
    return result


def verify(out, gpu, timeout, expected=None):
    pre, jobs, receipt = unfreeze(out, expected)
    target = out/"verification"
    target.mkdir()
    rows = []
    for case in pre["plan"]["cases"]:
        group = [j for j in jobs if j["case"] == case]
        request = [dict(folder=str(target/job["id"]), control=job["condition"]["control"],
                        candidate=job["candidate"], obs_sha256=sha(obs(case)))
                   for job in group if "candidate" in job]
        error = None
        if request:
            path = target/(case+".json")
            write(path, dict(case=case, gpu=gpu, jobs=request))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", REPLAY_GPU=str(gpu),
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            env.pop("PYTHONPATH", None)
            env.pop("PRESS_DIR", None)
            cmd = [env.get("ISAAC_PYTHON", sys.executable), "-u", "-m", "experiments.worker", str(path)]
            print("Verifying", case, "in Isaac Sim", flush=True)
            logfile = target/(case+".log")
            try:
                with logfile.open("xb") as log:
                    subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                if ("BATCH_COMPLETE "+case) not in logfile.read_text(errors="replace"):
                    error = "missing_batch_receipt"
            except (OSError, subprocess.SubprocessError) as e:
                error = type(e).__name__
        for job in group:
            folder = target/job["id"]
            reason = job["record"]["error"] or error
            if (folder/"error.json").exists():
                reason = load(folder/"error.json")["error"]
            try:
                x = None if reason else load(folder/"observation.json")
                rows.append(evaluate(job, x, reason))
            except (KeyError, OSError, ValueError, TypeError, OverflowError) as e:
                rows.append(evaluate(job, None, f"measurement_error: {e}"[:250]))
    unfreeze(out, receipt)
    return rows, receipt


def demo(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    refs = {}
    for case in CASES:
        refs[case] = digest(spec(case))
        for name, control in ROLES.items():
            data = load(EXAMPLES/case/(name+".json"))
            m = dict(name=name, control=control, backend="archive")
            job = dict(condition=m, case=case, repeat=1, id=case+"-"+name)
            rows.append(evaluate(job, data))
    return rows, digest(dict(references=refs, observations=[r["evidence_digest"] for r in rows]))
