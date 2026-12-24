"""Per-window sensor ledger, coverage checks and bounded author-facing references."""
from collections import Counter
from pathlib import Path
import os
from experiments.io import load,sha,write,plain,digest,ROOT
from . import sensors
from .metric import check,finite,priority
from .worker import adapter

PANEL=load(ROOT/"examples/study17/allocation.json")["panels"]["17"]
TASKS={17:PANEL["order"],39:[487,486],5:[99]}
CHANNELS=sensors.MODALITIES

def verify(case,signals):
    check(case["task"]==signals["task"] and case["episode"]==signals["episode"],"Recording mismatch")
    check(signals["sources"]["obs.npz"]==(sha(Path(case["obs"])) if "obs" in case else case["obs_sha256"]) and
          signals["manifest_digest"]==sensors.LFS_DIGEST and signals["revision"]==sensors.REVISION,
          "Input provenance mismatch")
    rows=signals["records"]
    ids={r["id"]:r for r in rows}
    wins=case["windows"]
    check(len(rows)==len(ids)==len(wins)*len(CHANNELS),"Missing or duplicate evidence cells")
    counts=Counter()
    matrix=[]
    for i,w in enumerate(wins,1):
        ok=[]
        for channel in CHANNELS:
            rec=ids.get(f"R{i}.{channel}")
            check(rec and rec["stage"]==w["id"] and rec["object"]==w["object"] and
                  rec["modality"]==channel and rec["arm"]==w["arm"] and rec["source"] and
                  tuple(rec["frames"])==sensors._window(w,w["end"]+1),"Incorrect window or modality reference")
            if rec["status"]=="available":
                check(rec["values"] and all(finite(x) for x in rec["values"].values()),"Unusable measurement")
                ok.append(channel)
                counts[channel]+=1
            else:
                check(rec["status"] in ("missing","unreliable","occluded") and rec["reason"].strip(),
                      "Explain every unavailable measurement")
        check({"action","state","velocity","effort"}<=set(ok),"Required robot signal missing")
        check({"rgb","wrist"}&set(ok),"No real camera evidence")
        matrix.append(dict(stage=w["id"],object=w["object"],available=ok))
    return dict(available=sum(counts.values()),expected=len(rows),windows=len(wins),
                channels={k:counts[k] for k in CHANNELS},matrix=matrix)

def prepare(root,task,episodes):
    # Make only verified, finite measurements available. No solver scores or test feedback here.
    for ep in episodes:
        case=adapter(task).case(ep)
        path=root/"evidence"/f"{ep}.json"
        if not path.exists():
            signals=sensors.extract(case)
            signals["extractor_sha256"]=sha(Path(sensors.__file__))
            verify(case,signals)
            write(path,signals)
        data=load(path)
        check(data["extractor_sha256"]==sha(Path(sensors.__file__)),"Sensor extractor changed")
        coverage=verify(case,data)
        cf=root/"coverage"/f"{ep}.json"
        if not cf.exists():write(cf,coverage)
        check(coverage==load(cf),"Coverage ledger changed")
        print("SENSORS",task,ep,coverage["available"],"/",coverage["expected"],flush=True)


def packet(case,data):
    """Exclude private paths and whole videos. Preserve per-stage measurements and missingness."""
    coverage=verify(case,data)
    ep=case["episode"]
    weights=priority(case)
    byid={x["id"]:x for x in data["records"]}
    out={}
    for i,w in enumerate(case["windows"],1):
        point=f"E{ep}.{i}"
        node=dict(stage=w["id"],object=w["object"],arm=w["arm"],frames=byid[f"R{i}.state"]["frames"],
                  challenge=weights[w["id"]]["reasons"],observed={})
        for key in CHANNELS:
            rec=byid[f"R{i}.{key}"]
            if rec["status"]=="available":
                node["observed"][key]=rec["values"]
            else:
                node.setdefault("unavailable",{})[key]=[rec["status"],rec["reason"]]
        out[point]=node
    return out


def related(k,obj,w):
    if obj=="station":return True
    if obj.endswith("_bin"):
        index={"blue_bin":["pepper"],"orange_bin":["figurine"],"yellow_bin":["watch"]}
        return any(o in w["object"] for o in index[obj])
    if obj=="all_buttons":return w["object"] in ["left","middle","confirm"]
    if obj=="analog_watches":return w["object"] in ["red_band_watch","yellow_band_watch"]
    if k in ("rack_mu","rack_mass","table_mu"):return w["object"]=="rack" or w["stage"].endswith(("_thread","_release"))
    if k in ("mug_mass","mug_mu"):return w["object"].endswith("_mug")
    return obj==w["object"]


def admissible(params,real):
    out={}
    for k,v in params.items():
        scope=[i for i,w in real.items() if related(k,v["object"],w)]
        check(scope,"No related observed window for "+k)
        out[k]=scope
    return out


def cite(answer,query):
    """Check traceability. A linked hypothesis does not prove causation."""
    real=query["real"]
    refs=query["allowed"]
    params=query["priors"]["parameters"]
    check(set(answer)=={"rationale","models","parameters","channels","episodes"},"Unexpected modeler keys")
    def reason(text):
        check(type(text) is str and 8<=len(text.strip())<=1800,"A short substantive reason is required")
    reason(answer["rationale"])
    for name,keys in [("parameters",params),("channels",CHANNELS),("episodes",map(str,query["episodes"]))]:
        check(set(answer[name])==set(keys),"Incomplete review "+name)
    used=set();links=[]
    for k,p in answer["parameters"].items():
        check(set(p)=={"window","channel","prior","prediction"} and p["prior"]=="P."+k and
              p["window"] in refs[k],"Wrong evidence or prior for "+k)
        x=real[p["window"]]
        ch=p["channel"]
        check(ch in x["observed"],"Unavailable channel for "+k)
        used.add(ch)
        reason(p["prediction"])
        links.append(dict(parameter=k,window=p["window"],stage=x["stage"],object=x["object"],channel=ch,
                          measured=x["observed"][ch],prior=p["prior"],prediction=p["prediction"]))
    for ch,entry in answer["channels"].items():
        check(set(entry)=={"window","reason"},"Channel review must cite a window or defer")
        reason(entry["reason"])
        point=entry["window"]
        if point=="defer":
            check(ch not in used,"Cited channel marked deferred")
        else:
            check(point in real and ch in real[point]["observed"],"Unavailable sensor citation")
            used.add(ch)
    for ep,entry in answer["episodes"].items():
        check(set(entry)=={"window","finding"} and entry["window"] in real and entry["window"].startswith(f"E{ep}."),
              "A calibration episode was ignored or crossed")
        reason(entry["finding"])
    return dict(links=links,used=sorted(used),deferred=sorted(set(CHANNELS)-used),
                evidence_sha256=digest(real),scope="References verified. Model attention and causal explanations are not directly observable.")


if __name__=="__main__":
    import sys
    t=int(sys.argv[1])
    prepare(Path(sys.argv[2]),t,TASKS[t])
