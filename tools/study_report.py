"""Independent receipt check, paired tables and offline viewer for the ten-episode study."""
import csv
import hashlib
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import fmean
from tempfile import mkdtemp

import numpy as np

from experiments.io import load,parse,sha,write
from multidemo.author import verify_packet
from multidemo.contract import check_plan, RULE
from multidemo.controller import item,verify_freeze
from tools.study_bank import recorded,audit_bank


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sessions(root):
    proposals=load(root/"proposals.json")
    records=[]
    for k in (1,2,3):
        dest=verify_packet(root,k)
        plan=check_plan(load(dest/"model.json"))
        require(plan==proposals[str(k)] and len(plan["models"])==3,"Unexpected model proposal")
        attempts=[f for f in sorted(dest.glob("attempt-*/usage.json"))]
        valid=[]
        for f in attempts:
            d=load(f)
            ans=f.parent/"answer.txt"
            if (d["cli_exit"]==0 and d["thread_digest"] and d["usage"] and not d["tools"]
                    and ans.is_file() and parse(ans.read_text())==plan):
                valid.append(d)
        require(len(valid)<=1,"Ambiguous CLI provenance")
        d=valid[0] if valid else {}
        records.append(dict(k=k,provenance="codex" if valid else "supplied JSON",
            attempts=len(attempts),thread_digest=d.get("thread_digest"),seconds=d.get("seconds"),
            usage=d.get("usage"),request=load(dest/"receipt.json"),proposal_sha256=sha(dest/"model.json")))
    hashes=[r["thread_digest"] for r in records if r["thread_digest"]]
    require(len(set(hashes))==len(hashes),"Reused modeler session")
    return records


def check_commands(root,rows):
    seen={}
    for r in rows:
        if r.get("error"):
            continue
        key=(r["episode"],r["control"])
        with np.load(root/"runs"/r["id"]/"states.npz",allow_pickle=False) as s:
            cmd=np.ascontiguousarray(s["commands"],dtype="<f8")
        checksum=hashlib.sha256(cmd.tobytes()).hexdigest()
        require(checksum==r["command_sha256"]==seen.setdefault(key,checksum),"Commands changed within a stream")
        if r["control"] in ("measured","direct"):
            with np.load(root/"packets"/str(r["episode"])/"obs.npz",allow_pickle=False) as z:
                expected=z["q"][1:] if r["control"]=="measured" else z["a"][:-1]
                require(np.array_equal(cmd,expected),"Raw or measured command mismatch")


def audit(root):
    root=Path(root)
    p,f=verify_freeze(root)
    require(f["rule"]==RULE,"Ranking changed")
    provenance=sessions(root)
    events=[parse(x) for x in (root/"events.jsonl").read_text().splitlines()]
    def where(kind,label=None):
        hits=[i for i,x in enumerate(events) if x["stage"]==kind and (label is None or x.get("label")==label)]
        require(len(hits)==1,"Expected one "+kind+" "+str(label))
        return hits[0]
    sealed=where("model_proposals_sealed")
    frozen=where("all_models_frozen")
    require(where("registered")<where("stage_finished","baseline")<where("author_requested")
            <sealed<frozen<where("stage_started","heldout")<where("stage_finished","heldout"),"Invalid event order")
    require(events[where("registered")]["receipt"]==sha(root/"protocol.json") and
            events[sealed]["sha256"]==sha(root/"proposals.json") and events[frozen]["receipt"]==sha(root/"freeze.json"),
            "Stage receipt changed")
    base=recorded(root,"baseline",[item("base",e,{}) for e in p["order"][:3]])
    fit_rows=base.copy()
    jobs=[]
    for k in ("3","2","1"):
        d=f["folds"][k]
        require(d["calibration_rows"][0]==base[:int(k)] and len(d["calibration_rows"])==4,"Incorrect nominal calibration")
        for ix,m in enumerate(d["models"][1:],1):
            label=f"fit-k{k}-m{ix}"
            require(sealed<where("stage_started",label)<where("stage_finished",label)<frozen,"Fit outside calibration")
            rr=recorded(root,label,[item(label,e,m) for e in d["calibration"]])
            require(rr==d["calibration_rows"][ix],"Frozen calibration differs from solver receipts")
            fit_rows+=rr
        jobs.extend(item("test-k"+k,e,d["model"],visual=k=="3") for e in p["splits"][k]["test"])
    for name in ("direct","measured"):
        jobs.extend(item("control-"+name,e,f["folds"]["3"]["model"],name) for e in p["common_test"])
    require(load(root/"testing-started.json")==dict(receipt=sha(root/"freeze.json"),jobs=jobs),"Test plan changed")
    rows=recorded(root,"heldout",jobs)
    require((len(fit_rows),len(rows))==(21,38),"Incorrect primary denominator")
    check_commands(root,fit_rows+rows)
    print("AUDIT OK | 21 calibration + 38 evaluation trials |",sum(d["provenance"]=="codex" for d in provenance),
          "distinct verified Codex sessions | solver errors",sum(bool(r.get("error")) for r in fit_rows+rows))
    if (root/"bank/complete.json").is_file():
        require(where("bank_registered")<where("stage_started","heldout") and
                events[where("bank_registered")]["sha256"]==sha(root/"bank/protocol.json") and
                events[where("bank_frozen")]["sha256"]==sha(root/"bank/freeze.json"),"Bank provenance changed")
        if load(root/"bank/complete.json")["jobs"]:
            require(max(where("bank_frozen"),frozen)<where("stage_started","bank-heldout"),"Bank tests predate freeze")
        groups=audit_bank(root,rows)
        check_commands(root,fit_rows+rows+load(root/"stages/bank-fit.json")["rows"]+sum(groups.values(),[]))
        print("BANK AUDIT OK | shared proposal bank, common seven episodes")
    return rows


def seq(xs):
    return "".join("LMC"[i] for i in xs)


def reasons(r):
    return (["solver_error"] if r.get("error") else
            list(dict.fromkeys(r.get("invalid",[])+r.get("failed",[])+(["crf_below_threshold"] if r["score"]<80 else []))))


def summary(group,k,rows):
    require(rows and len({r["episode"] for r in rows})==len(rows),"Empty or duplicated panel")
    good=[r for r in rows if not r.get("error")]
    def mean(key):
        return fmean(r.get(key,0.) for r in rows)
    return dict(group=group,k=int(k),episodes=len(rows),accepted=sum(r["accepted"] for r in rows),
        physical_pass=sum(r["physical_pass"] for r in good),exact_observed=sum(r["simulated"]==r["observed"] for r in good),
        exact_instruction=sum(r["simulated"]==r["issued"] for r in good),
        incomplete_sources=sum(not r["source_complete"] for r in good),errors=len(rows)-len(good),
        crf_mean=mean("score"),crf_min=min(r["score"] for r in rows),contact_f1=mean("contact_f1"),
        response=mean("response"),coverage=mean("coverage"),
        drift_max_mm=max((r["base_drift_mm"] for r in good),default=None),
        tcp_rms_mean_mm=fmean(r["tcp_rms_mm"] for r in good) if good else None,
        measured_events=sum(len(r["observed"]) for r in good),
        simulated_events=sum(len(r["simulated"]) for r in good),instruction_events=sum(len(r["issued"]) for r in good))


def panels(p,f,rows,bank=None):
    output=[]
    for k in ("3","2","1"):
        fold=f["folds"][k]
        tests=[r for r in rows if r["id"].startswith("test-k"+k+"-")]
        common=[r for r in tests if r["episode"] in p["common_test"]]
        require([r["episode"] for r in tests]==p["splits"][k]["test"] and
                [r["episode"] for r in common]==p["common_test"],"Missing, repeated or reordered test")
        output.extend([("calibration",k,fold["calibration_rows"][fold["selected"]]),
                       ("all_tests",k,tests),("common",k,common)])
    for name in ("direct","measured"):
        selected=[r for r in rows if r["id"].startswith("control-"+name+"-")]
        require([r["episode"] for r in selected]==p["common_test"],"Missing command control")
        output.append((name,"3",selected))
    if bank:
        output.extend(("fixed_bank",k,bank[k]) for k in ("3","2","1"))
    return output


def csvfile(path,rows):
    def format_cell(x):
        if isinstance(x,(list,dict)):
            return json.dumps(x,ensure_ascii=False,separators=(",",":"))
        return x
    with path.open("x",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows({k:format_cell(x) for k,x in row.items()} for row in rows)


def detail(root,r):
    if r["error"]:
        return []
    src=root/"runs"/r["id"]
    score=load(src/"score.json")
    obs=load(src/"observation.json")["values"]
    stages=[]
    with np.load(src/"substeps.npz",allow_pickle=False) as z:
        trace=z["stroke"]
    for i,(s,b) in enumerate(zip(score["stages"],r["observed"],strict=True),1):
        a,end=s["window"]
        target,frame=s["reference"][0]
        triggers=obs[f"press_{i}_triggers"]
        peak=trace[(a-1)*8+1:end*8+1,b].max()
        stages.append(dict(id=r["id"],episode=r["episode"],stage=i,expected_pair=target,frame=frame,
                    contacts=s["observed"],contact_f1=s["contact"]["f1"],triggers=seq(triggers),
                    correct_trigger=triggers==[b],max_stroke_mm=round(float(peak),4)))
    return stages


def save_report(root,rows):
    root=Path(root)
    p,f=verify_freeze(root)
    require(rows==audit(root),"Report differs from measured outcomes")
    bank=audit_bank(root,rows) if (root/"bank/complete.json").exists() else None
    sets=panels(p,f,rows,bank)
    results=[summary(*x) for x in sets]
    trials=[r for file in sorted((root/"stages").glob("*.json")) for r in load(file)["rows"]]
    steps={r["id"]:detail(root,r) for r in trials}
    primary=next(rr for name,k,rr in sets if name=="common" and k=="3")
    paired=[]
    for i,ep in enumerate(p["common_test"]):
        d=dict(episode=ep)
        for name,k,rr in sets:
            if name in ("common","direct","measured","fixed_bank"):
                d[f"{name}_k{k}"]=rr[i]["score"]
        d["delta_k3_k1"]=d["common_k3"]-d["common_k1"]
        d["delta_k3_k2"]=d["common_k3"]-d["common_k2"]
        paired.append(d)
    report=dict(protocol_sha256=sha(root/"protocol.json"),freeze_sha256=sha(root/"freeze.json"),
                source=load(root/"allocation.json")["revision"],order=p["order"],common=p["common_test"],
                summary=results,paired=paired,sessions=sessions(root),solves=len(trials),
                failures=dict(Counter(a for r in primary for a in reasons(r))),
                selected={k:d["model"] for k,d in f["folds"].items()},
                fixed_bank_selected=load(root/"bank/freeze.json")["selected"] if bank else None)
    out=root/"report"
    if out.exists():
        out=Path(mkdtemp(dir=root,prefix="report-"))
    else:
        out.mkdir()
    write(out/"results.json",report)
    csvfile(out/"summary.csv",results)
    csvfile(out/"paired.csv",paired)
    csvfile(out/"trials.csv",trials)
    csvfile(out/"stages.csv",sum(steps.values(),[]))
    from tools.study_viewer import render
    (out/"index.html").write_text(render(report,sets,steps),encoding="utf-8")
    print("REPORT",out)
    for r in results:
        print(r["group"],r["k"],f"{r['accepted']}/{r['episodes']}",round(r["crf_mean"],3))
    return out
