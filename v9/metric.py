"""CRF-v2. Bounded stage-weighted fidelity, lower-tail sensitivity and separate validity gates."""
from collections import defaultdict
from statistics import fmean
from math import ceil, isfinite, fsum
from experiments.metric import score as legacy
from experiments.io import digest

VERSION="CRF-v2"
WEIGHTS=dict(assets=.05, interaction=.35, dynamics=.30, protection=.15, goal=.15)
PASS_AT=80.
RULES=dict(version=VERSION,weights=WEIGHTS,pass_at=PASS_AT,tail_fraction=.20,
           aggregation=[.60,.25,.15],critical_weight=2.,
           policy="Stage weights depend on source windows only. Episode results have equal weight. Missing required observations and all existing hard gates block a pass.")

def check(x,msg):
    if not x: raise ValueError(msg)

def finite(x):
    return type(x) in (int,float) and isfinite(x)

def priority(case):
    """Static challenges. No trial results, candidate or score enters this function."""
    out={}
    previous=None
    for w in case["windows"]:
        k=w["id"]
        tags=[]
        if case["task"]==17:
            if w["off_center_mm"]>=12: tags.append("eccentric >=12 mm")
            if previous and previous["button"]==w["button"] and w["peak_frame"]-previous["peak_frame"]<=30:
                tags.append("same button within 1 s")
            if w["button"]==2: tags.append("confirm")
        elif case["task"]==39:
            if "watch" in w["object"]: tags.append("flexible watch")
            if "miss" in k: tags.append("failed pickup")
            if k.endswith("_place"): tags.append("release near objects")
        elif case["task"]==5 and k.endswith(("_thread","_release")):
            tags.append("threading or free support")
        check(k not in out,"Duplicate stage")
        out[k]=dict(weight=RULES["critical_weight"] if tags else 1.,reasons=tags)
        previous=w
    return out


def aggregate(items):
    """60% importance-weighted mean, 25% worst fifth and 15% weakest observation."""
    rows=list(items)
    check(rows and all(finite(v) and 0<=v<=1 and finite(w) and w>0 for v,w in rows),"Bad aggregate inputs")
    a,b,c=RULES["aggregation"]
    rows.sort()
    def average(t):
        return fsum(x*w for x,w in t)/fsum(w for _,w in t)
    return a*average(rows)+b*average(rows[:ceil(len(rows)*RULES["tail_fraction"])])+c*rows[0][0]


def continuous(p):
    x,t,h=p["value"],p["target"],p["tol"]
    check(p["kind"] in ("abs","min","max") and finite(t) and finite(h) and h>0,"Invalid reference scale")
    check(p["origin"] in ("measured","guard","proxy") and p["source"] and p["unit"]
          and type(p["required"]) is bool,"Invalid provenance")
    if x is None:
        return 0.,False
    check(finite(x),"Nonfinite probe")
    if p["kind"]=="abs":
        distance=abs(x-t)/h
        ok=distance<=1.
    else:
        # Continuous margin before a bound, no reward for excessive force/travel.
        e=(x-t) if p["kind"]=="max" else (t-x)
        ok=e<=0
        distance=max(0.,e/h)
    return 1/(1+distance*distance),ok


def rule_credit(r):
    if r["error"] is None:
        return 0.
    x=r['observed']
    if r["kind"]=="max" and r["target"]>0 and finite(x):
        # Risk grows smoothly when residual motion approaches a protection limit.
        return min(r["credit"],1/(1+(max(0.,x)/r["target"])**4))
    return r["credit"]


def signature(obs):
    return digest(dict(spec=obs['spec'],probes=[{k:v for k,v in row.items() if k!='value'}
                                               for row in obs['probes']]))


def evaluate(obs,case):
    spec,data=obs["spec"],obs["data"]
    base=legacy(spec,data)
    weights=priority(case)
    check([s['id'] for s in base['stages']]==list(weights),"Unscored or reordered windows")
    stages={s['id']:dict(**weights[s['id']],contact=s['contact']['credit'],interaction=s["interaction"],
                          response=s["response"],observed=s["observed"],probes=[]) for s in base["stages"]}
    probe_ids=set()
    failures=list(base["failed"])
    missing=list(base["missing"])
    invalid=list(base["invalid"])
    for r in base['rules']:
        if r['group']=='assets' and not r['within'] and r['id'] not in invalid:
            invalid.append(r["id"])
    for p in obs["probes"]:
        name=p['id']
        check(name and name not in probe_ids and p["stage"] in stages and p["object"],"Missing or repeated probe identity")
        probe_ids.add(name)
        credit,ok=continuous(p)
        if not ok and p["required"]:
            (missing if p["value"] is None else failures).append("dynamics/"+name)
        stages[p["stage"]]["probes"].append(dict(**p,credit=credit,within=ok))
    # Every instrumented stage has one vote. Many easy probes cannot drown an entire failure.
    dyn=[]
    for s in stages.values():
        if s["probes"]:
            s["dynamics"]=aggregate((r["credit"],1.) for r in s["probes"])
            dyn.append((s["dynamics"],s["weight"]))
    check(dyn,"No dynamic probes")
    inter=aggregate((s["interaction"],s["weight"]) for s in stages.values())
    group=lambda kind:aggregate((rule_credit(r),1.) for r in base["rules"] if r["group"]==kind)
    parts=dict(assets=base["parts"]["assets"],interaction=inter,dynamics=aggregate(dyn),
               protection=group("protection"),goal=group("goal"))
    # Report score without hiding score/acceptance disagreement.
    total=0. if invalid else fsum(v*WEIGHTS[k] for k,v in parts.items())*100
    supported=spec.get("instruction_supported",True)
    if not supported: failures.append("unsupported_instruction")
    if spec.get("instruction_sequence") is not None and spec["instruction_sequence"]!=data["values"]["sequence"]:
        failures.append("instruction_sequence")
    valid=not invalid and not missing
    passed=valid and not failures and total>=PASS_AT
    return dict(version=VERSION,score=total,weights=WEIGHTS,parts=parts,accepted=passed,
                status="invalid" if not valid else "pass" if passed else "provisional",
                failed=list(dict.fromkeys(failures)),missing=missing,invalid=invalid,reference_supported=supported,
                legacy_score=base["score"],legacy_physical_pass=base["accepted"],
                contact_f1=base["contact_f1"],response=base["response"],stages=stages,
                signature=signature(obs),n_probes=len(probe_ids),instrumented_stages=len(dyn),
                probe_coverage=sum(p["value"] is not None for p in obs["probes"])/len(probe_ids))


def rank(rows):
    if not rows or any(r.get('error') or r['status']=='invalid' for r in rows):
        return None
    return (sum(r["accepted"] for r in rows),fmean(r['score'] for r in rows),min(r['score'] for r in rows))
