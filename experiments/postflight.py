"""Score trusted run directories independently of scene generation and rendering."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from .io import ROOT, EXAMPLES, digest, load, sha, write
from .metric import score
from .report import report

DIRS = {13:"cover13_130",17:"press17_170",20:"wire20b_238",39:"flex39c"}


def ensure_runtime():
    # CPU verification may run outside Kit. Never install packages or import from the trial.
    deps = ROOT.parent/"robodojo-replay/.deps"
    if Path(sys.executable).resolve().parent == Path("/usr/bin"):
        dist = Path("/usr/lib/python3/dist-packages")
        if (dist/"scipy").exists():
            sys.path.insert(0, str(dist))
        if (deps/"pxr").exists():
            sys.path.append(str(deps))
    try:
        import pxr.Usd
    except ImportError as e:
        raise RuntimeError("OpenUSD Python bindings required. Set R2S_VERIFY_PYTHON to a Python with usd-core, numpy and scipy.") from e


def default_inputs(task, episode, ref, obs):
    key = f"{task}-{episode}"
    if ref is None:
        ref = EXAMPLES/key/("annotations.json" if task==39 else "reference.json")
    if obs is None and (EXAMPLES/key/"obs.npz").exists():
        obs=EXAMPLES/key/"obs.npz"
    if obs is None:
        if task == 39:
            obs = ROOT/f"outputs/flex39/work/{episode}/obs.npz"
            if not obs.exists():
                obs = ROOT/"projects/39/episode/obs.npz"
        else:
            obs = ROOT/"outputs"/DIRS[task]/"work/obs.npz"
    return ref, obs


def verify(folder, ref, obs, output, mode, case=None):
    from .extract import extract, path_setup
    from .scene import audit
    path_setup()
    definition = load(ref)
    actual = definition.get("case") or f"{definition['task']}-{definition['episode']}"
    if case and actual != case:
        raise ValueError("Reference does not match requested case")
    case = actual
    known = definition.get("obs_sha256")
    if known and obs.is_file() and sha(obs) != known:
        raise ValueError("Observation hash differs from the annotation source")
    if mode == "construct":
        checks = audit(folder/"construction.usdc", case, definition)
        if case.startswith("39-"):
            from .watch import watch_assets
            assets, diagnostics = watch_assets(folder)
            checks.update(assets)
            write(output/"asset_diagnostics.json", diagnostics)
        write(output/"construction.json", dict(case=case, checks=checks, score=None,
              status="requires_replay", reason="No contact history exists at reset."))
        print("Construction only. No CRF until replay.", output)
        return False
    if case.startswith("39-"):
        from .watch import measure
        spec, data, trace = measure(folder, definition, obs)
        write(output/"grasps.json", trace)
    elif case.startswith("13-"):
        from .cover import measure
        spec, data = measure(folder, definition, obs)
    else:
        spec, data = definition, extract(folder, definition, obs)
    result = score(spec, data)
    if (case=="39-487" and (folder/"replay.usdc").exists() and
            (folder/"frames/wrist_0911.jpg").exists() and (folder/"pad_points.csv").exists()):
        from tools.check_watch_projection import main as check_view
        check_view(["--run",str(folder),"--render",str(folder),"--out",str(output/"projection")])
        result["view_diagnostic"]=load(output/"projection/projection.json")
    provenance = dict(reference_sha256=sha(ref), spec_sha256=digest(spec),
                      observation_sha256=digest(data), mode=mode,
                      implementation={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    write(output/"reference.json", spec)
    write(output/"observation.json", data)
    prior_path = ROOT/"experiments/physics_priors.json"
    provenance["prior_sha256"] = sha(prior_path)
    write(output/"provenance.json", provenance)
    write(output/"score.json", result)
    control = data["diagnostics"].get("action_source",mode)
    row = dict(result, id=case+"-"+mode, condition=mode, control=control, backend="physx",
               repeat=1, error=None, calls=0, tokens=None, seconds=None)
    report(output, [row], digest(provenance), "Post-replay verification")
    print("CRF", case, f"{result['score']:.2f}", "PASS" if result["accepted"] else "FAIL",
          "coverage", round(result["coverage"], 3), "details", output/"score.json", flush=True)
    return result["accepted"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--task",type=int,choices=DIRS)
    p.add_argument("--episode",type=int)
    p.add_argument("--reference",type=Path)
    p.add_argument("--obs",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--mode", default="replay")
    p.add_argument("--strict",action="store_true")
    a = p.parse_args(argv)
    if (a.task is None) != (a.episode is None) or (a.task is None and not a.reference):
        p.error("Supply --task and --episode, or an independent --reference")
    folder = a.run.resolve(strict=True)
    if not folder.is_dir():
        p.error("Run must be a directory")
    task, ep = a.task, a.episode
    if not task:
        definition = load(a.reference)
        if "case" in definition:
            task, ep = map(int, definition["case"].split("-"))
        else:
            task, ep = definition["task"],definition["episode"]
    ref,obs = default_inputs(task, ep, a.reference, a.obs)
    out = a.out or folder/"crf"
    if out.exists() and not a.out:
        out = Path(tempfile.mkdtemp(prefix="crf-", dir=folder))
    else:
        out.mkdir(parents=True,exist_ok=False)
    try:
        ensure_runtime()
        passed = verify(folder, ref, obs, out, a.mode, f"{task}-{ep}")
    except Exception as e:
        write(out/"error.json", dict(status="unverified", reason=str(e), accepted=False, score=None))
        raise
    return 2 if a.strict and not passed else 0


if __name__ == "__main__":
    sys.exit(main())
