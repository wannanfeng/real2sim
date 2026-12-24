"""Deterministic, unit-aware calibration proposals. No automatic writes to physics."""
import argparse
import math
from pathlib import Path
from .io import load, write, digest

CATALOG = load(Path(__file__).with_name("physics_priors.json"))


def propose(key, *, official=None, measured=None, current=None, trials=(), catalog=CATALOG):
    """A one-factor design. Narrow only with labelled calibration observations."""
    info = catalog["parameters"][key]
    lo, hi = info["search"]
    def finite(x):
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError("Expected a nonnegative finite physical quantity")
        return x
    note = dict(parameter=key, unit=info["unit"], catalog_id=digest(catalog),
                sources=[catalog["sources"][i] for i in info["source_ids"]],
                observed=info["observations"], condition=info["condition"],
                policy=catalog["policy"], proposed_interval=[lo, hi])
    for origin, value in (("official", official), ("measured", measured)):
        if value is not None:
            return dict(note, locked=True, origin=origin, candidates=[finite(value)])
    if current is not None:
        note.update(current=finite(current), outside_proposal=not lo <= current <= hi)
    samples = {}
    for row in trials:
        if row["split"] != "calibration" or row["parameter"] != key or row["unit"] != info["unit"]:
            raise ValueError("Only calibration evidence for this quantity and unit is admissible")
        x = finite(row["value"])
        if not lo <= x <= hi or x in samples:
            raise ValueError("Duplicate trial or trial outside proposed interval")
        samples[x] = finite(row["loss"])
    center = info["center"]
    if samples:
        if len(samples) < 3:
            raise ValueError("At least three calibration settings required for refinement")
        if max(samples.values())-min(samples.values()) <= 1e-9:
            return dict(note, locked=False, origin="unidentifiable", candidates=[])
        grid = sorted(samples)
        best = min(grid, key=lambda x: (samples[x], abs(x-center)))
        i = grid.index(best)
        lo = grid[i-1] if i else lo
        hi = grid[i+1] if i+1 < len(grid) else hi
        center = best
        note.update(best_sample=best, boundary=i in (0,len(grid)-1))
    settings = [center, (lo+center)/2, (center+hi)/2, lo, hi]
    return dict(note, origin="calibration" if samples else "analogue", locked=False,
                search_interval=[lo,hi], candidates=list(dict.fromkeys(
                    round(v,8) for v in settings if not any(abs(v-x)<1e-8 for x in samples))))


def pair_mu(a, b):
    """Combine already resolved shape materials in PhysX priority order."""
    names = ["average", "min", "multiply", "max"]
    mode = names[max(names.index(m["mode"]) for m in (a,b))]
    def combine(x, y):
        return {"min":min(x,y), "multiply":x*y, "max":max(x,y), "average":(x+y)/2}[mode]
    return dict(mode=mode, **{k:combine(a[k], b[k]) for k in ("static","dynamic")})


def main(args=None):
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parameter", choices=CATALOG["parameters"])
    for key in ("official","measured","current"):
        p.add_argument("--"+key, type=float)
    p.add_argument("--trials", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args(args)
    result = propose(a.parameter, official=a.official, measured=a.measured, current=a.current,
                     trials=load(a.trials) if a.trials else ())
    if a.out:
        write(a.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
