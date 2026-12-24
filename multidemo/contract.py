"""Validation rules at the Python / Codex / PhysX boundary."""
from pathlib import Path
from statistics import fmean
from experiments.candidate import BOUNDS, valid
from experiments.io import ROOT, load, sha, digest
from .sampling import panel

SCRIPTS=ROOT/"scripts/real2sim"
FIELDS=BOUNDS["17-170"]
MAX_ALTERNATIVES=5
RULE="Maximize mandatory-pass count, then mean CRF, then minimum CRF, then earlier proposal. One vote per calibration episode."


def validate_model(model):
    if type(model) is not dict or not set(model).issubset(FIELDS):
        raise ValueError("Only registered, uncertain, task-shared physics parameters are allowed")
    for k,x in model.items():
        if not valid(x,*FIELDS[k]):
            raise ValueError(f"Out of bounds: {k}")
    return model


def check_plan(obj):
    if set(obj)!={"rationale","models"} or not isinstance(obj["rationale"],str) or not obj["rationale"].strip():
        raise ValueError("A model rationale and a list of physics candidates are required")
    models=obj["models"]
    if not isinstance(models,list) or not 1<=len(models)<=MAX_ALTERNATIVES:
        raise ValueError("Invalid number of alternatives")
    ids=set()
    for m in [{}]+models:
        full=load(SCRIPTS/"world.json")
        full.update(validate_model(m))
        key=digest(full)
        if key in ids:
            raise ValueError("Duplicate candidate")
        ids.add(key)
    return obj


def rank(rows):
    if not rows or any(r.get("error") or r["coverage"]!=1 or r["invalid"] for r in rows):
        return None
    values=[r["score"] for r in rows]
    return (sum(r["accepted"] for r in rows),fmean(values),min(values))


def choose(models, results, train):
    if len(models)!=len(results):
        raise ValueError("Candidate results missing")
    valid_models=[]
    for index,rows in enumerate(results):
        if [r["episode"] for r in rows]!=train:
            raise ValueError("The selection function may read calibration rows only")
        reward=rank(rows)
        if reward is not None:
            valid_models.append((reward,-index))
    if not valid_models:
        raise ValueError("No candidate completed every calibration replay with valid evidence")
    return -max(valid_models)[1]


def validate_inputs(root):
    p=panel(root,17)
    ev=load(root/"evidence.json")
    if (ev["allocation_sha256"]!=sha(root/"allocation.json")
            or set(ev["packets"])!=set(map(str,p["order"]))):
        raise ValueError("Episode set or allocation changed")
    for ep,records in ev["packets"].items():
        folder=root/"packets"/ep
        if not {"reference.json","obs.npz","initial.npy","metadata.json","layout.json","digits.json","anchors.json","sources.json"}<=set(records):
            raise ValueError("Incomplete observation packet")
        for name,expected in records.items():
            if sha(folder/name)!=expected:
                raise ValueError("Changed packet "+ep+"/"+name)
        if load(folder/"reference.json")["obs_sha256"]!=records["obs.npz"]:
            raise ValueError("Mismatched reference")
    return p


def inventory():
    paths=[p for p in SCRIPTS.iterdir() if p.suffix in (".json",".py",".npz")]
    paths+=[ROOT/f"experiments/{name}.py" for name in ("metric","protocols","scene","extract","candidate","io")]
    paths+=list((ROOT/"multidemo").glob("*.py"))
    pins=load(ROOT/"examples/experiment/asset_pins.json")
    assets={ROOT/"assets/i2rt"/n:d for n,d in pins["model"].items()}
    assets[ROOT/"assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl"]=pins["wheel_sha256"]
    for f,expected in assets.items():
        if sha(f)!=expected:
            raise ValueError("Untrusted asset "+f.name)
    return {str(f.relative_to(ROOT)):sha(f) for f in sorted(paths+list(assets))}
