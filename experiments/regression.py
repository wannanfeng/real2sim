"""Replay the numerical regression suite on CPU, including negative controls."""
import argparse
from pathlib import Path
from .io import EXAMPLES, digest, load
from .metric import score
from .report import report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args(argv)
    bundle=load(EXAMPLES/"regression.json")
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for item in bundle["observations"]:
        x=item["data"]
        key=x["case"]
        r=score(bundle["references"][key],x)
        if r["accepted"]!=item["expected_acceptance"] or abs(r["score"]-item["expected_score"])>1e-6:
            raise ValueError("Regression mismatch: "+item["id"])
        rows.append(dict(r,id=item["id"],control=item["control"],condition=item["condition"],backend="archive",
                         repeat=1, error=None,calls=0,tokens=None,seconds=None))
    report(args.out,rows,digest(bundle),"Frozen numerical tests. Includes expected failures")
    print("All regression decisions reproduced",len(rows))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
