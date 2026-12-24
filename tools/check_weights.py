#!/usr/bin/env python3
"""Paired descriptive sensitivity analysis for two internal conditions."""
import argparse
import csv
import itertools
import json
from pathlib import Path

KEYS = ["assets", "interaction", "protection", "goal"]
GRID = [w for w in itertools.product(range(1, 8), repeat=4) if sum(w) == 10]


def pairs(report, baseline, variant):
    def index(condition):
        group = [r for r in report["runs"] if r["condition"] == condition]
        out = {(r["case"], r["repeat"]): r for r in group}
        if len(group) != len(out) or not out:
            raise ValueError(f"Missing or duplicate condition rows for {condition}")
        return out
    a, b = index(baseline), index(variant)
    if a.keys() != b.keys() or baseline == variant:
        raise ValueError("Require distinct conditions on identical case and repeat sets")
    for key, x in sorted(a.items()):
        y = b[key]
        if any(r["error"] or r["missing"] or r["invalid"] for r in (x, y)):
            raise ValueError(f"Invalid or incomplete pair {key}. See primary report, no rows dropped.")
        if (x["diagnostics"]["command_sha256"] != y["diagnostics"]["command_sha256"] or
                x["diagnostics"]["obs_sha256"] != y["diagnostics"]["obs_sha256"] or
                x["control"] != y["control"] or x["weights"] != y["weights"] or x["version"] != y["version"]):
            raise ValueError(f"Incompatible inputs, controls or protocols for {key}")
        delta = [x["parts"][k]-y["parts"][k] for k in KEYS]
        diff = [10*sum(w*d for w, d in zip(weights, delta)) for weights in GRID]
        yield dict(case=key[0], repeat=key[1], first=baseline, second=variant,
                   control=x["control"], first_pass=x["accepted"], second_pass=y["accepted"],
                   contact_f1_delta=x["contact_f1"]-y["contact_f1"],
                   response_delta=x["response"]-y["response"],
                   paired_interaction_delta=delta[1], crf_delta=x["score"]-y["score"],
                   grid_size=len(GRID), first_higher=sum(d>1e-8 for d in diff),
                   ties=sum(abs(d)<=1e-8 for d in diff), min_delta=min(diff), max_delta=max(diff),
                   command_sha256=x["diagnostics"]["command_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--first", default="adapted")
    parser.add_argument("--second", default="stiffer")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = list(pairs(json.loads(args.results.read_text()), args.first, args.second))
    except ValueError as err:
        parser.error(str(err))
    with args.out.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['case']} repeat {r['repeat']}  CRF difference {r['crf_delta']:+.2f}  "
              f"first higher {r['first_higher']}/{r['grid_size']}  "
              f"range [{r['min_delta']:.2f}, {r['max_delta']:.2f}]")


if __name__ == "__main__":
    main()
