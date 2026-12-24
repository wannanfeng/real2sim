"""Deterministic geometric proposals for the expert acting on one calibration recording."""
from importlib import import_module
from pathlib import Path
from . import environment,priors,registration
from .metric import check
from experiments.io import load,plain,digest

def encode(prior,base,c):
    environment.validate(prior["task"],None,c,base)
    m=c["model"].copy()
    for k,(i,axis) in prior["registration"]["fields"].items():
        m[k]=c['table_mm'] if i<0 else c["layout"][i][axis]-base[i][axis]
    for k,x in prior["parameters"].items():
        if x["locked"]:m[k]=x["default"]
    priors.validate(prior,m)
    return m

def bootstrap(run,experts,pools):
    """Store source proposals, execute them and condition a second step on measured residuals.

    Each role receives only its own episode. Stage priors never consume a test trace.
    Compact verification uses the stored screening inputs and parent receipt.
    """
    task=run.task
    def propose(name,stage,prev=None):
        ep=run.p["roles"][name][0]
        base=run.cases[ep]["reset_layout"]
        key=f"agents/{name}/geometry-{stage}.json"
        parent=prev["receipt"] if prev is not None else None
        if run.archive or (not run.deep and not run.live):
            obj=load(run.root/key)
        else:
            fitter=import_module("v11.fit_"+environment.NAMES[task])
            if prev is None:
                options,report=fitter.propose(ep)
                # Use the unrefined geometry search for watches. Earlier studio
                # fits are not presented to a new modeling session.
                seed=options[-1] if task==39 else options[0]
            else:
                options,report=fitter.refine(ep,run.root/"runs"/prev["id"])
                seed=options[0]
            obj=plain(dict(candidate=seed,parent=parent,episode=ep,stage=stage,report=report))
        run.record(key,obj)
        check(obj["parent"]==parent and obj["episode"]==ep and obj["stage"]==stage,
              "Mismatched geometry seed or wrong episode")
        m=encode(run.prior,base,obj["candidate"])
        return m, (f"geometry-{name}-{stage}",[ep],m,"geometry",name)

    previous={}
    stages=["sweep"]
    if task==17 and not run.p["known"]:stages.append("refine")
    for stage in stages:
        jobs=[]
        for name in experts:
            prev=previous.get(name)
            if stage=="refine" and (prev is None or not prev["verdict"].get("strict_verified")):
                continue
            m,j=propose(name,stage,prev)
            if m not in pools[name]:
                pools[name].append(m)
                jobs.append(j)
        run.fit_jobs(jobs)
        for name in experts:
            ep=run.p["roles"][name][0]
            previous[name]=run.get(ep,pools[name][-1])
    return pools
