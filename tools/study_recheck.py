"""Portable CPU re-score of the published pilot measurements. This command does not launch Isaac or Codex."""
from experiments.io import ROOT,load,sha,digest
from experiments.metric import score
from multidemo.contract import choose,validate_inputs,check_plan
from tools.study_report import require,panels,summary,sessions

PILOT=ROOT/"examples/study17-pilot"
INPUTS=ROOT/"examples/study17"
PROTOCOL="4f6da95a781c8feb4138f48ed174da81d359e91bf6684f2eef72dc7fe925656e"
FREEZE="0f6a33e3415799f86031a3819aef8f3b4f30439129320c669bc62a3c900b21b3"
BANK="ad584483570e4357a7efe8e17bb792357d670a50873338bd479bf53704dbe215"


def check(folder=PILOT):
    p=validate_inputs(INPUTS)
    plan=load(folder/"protocol.json")
    require(sha(folder/"protocol.json")==PROTOCOL and plan["split"]==p,"Wrong protocol")
    require(plan["evidence"]==sha(INPUTS/"evidence.json") and plan["allocation"]==sha(INPUTS/"allocation.json"),
            "Unregistered inputs")
    f=load(folder/"freeze.json")
    require(sha(folder/"freeze.json")==FREEZE and f["proposals_sha256"]==sha(folder/"proposals.json"),
            "Wrong model freeze")
    require(f["protocol_sha256"]==PROTOCOL and sha(folder/"bank/freeze.json")==BANK,"Wrong pilot")
    require(all(r["provenance"]=="codex" for r in sessions(folder)),"Missing author receipt")
    commands={}
    trials={}
    jobs={}
    for file in sorted((folder/"stages").glob("*.json")):
        d=load(file)
        for j,r,s in zip(d["jobs"],d["rows"],d["records"],strict=True):
            uid=j["id"]
            ep=j["episode"]
            require(uid==r["id"]==s["id"] and uid not in trials and ep==r["episode"]==s["episode"],"Job ID mismatch")
            dest=folder/"runs"/uid
            require(sha(dest/"observation.json")==s["observation_sha256"] and digest(j["model"])==s["model_sha256"],
                    "Observation or model changed")
            ref=load(INPUTS/"packets"/str(ep)/"reference.json")
            obs=load(dest/"observation.json")
            cfg=load(dest/"config.json")
            y=score(ref,obs)
            diag=y["diagnostics"]
            k=(ep,j["control"])
            require(diag["obs_sha256"]==ref["obs_sha256"] and diag["command_sha256"]==r["command_sha256"]
                    ==commands.setdefault(k,r["command_sha256"]),"Input changed")
            require(diag["params_sha256"]==sha(dest/"config.json") and cfg["mode"]==j["control"]
                    and cfg["params"]==dict(load(ROOT/"scripts/real2sim/world.json"),**j["model"]),
                    "Changed physics")
            require(y["score"]==r["score"] and r["coverage"]==y["coverage"] and y["accepted"]==r["physical_pass"]
                    and r["contact_f1"]==y["contact_f1"] and r["response"]==y["response"]
                    and r["simulated"]==obs["values"]["sequence"] and r["issued"]==ref["instruction_sequence"]
                    and r["observed"]==ref["goal"][0]["target"] and r["base_drift_mm"]==obs["values"]["max_base_drift_mm"]
                    and r["source_complete"]==ref["instruction_supported"] and r["tcp_rms_mm"]==diag["tcp_rms_mm"],
                    "Measurement changed "+uid)
            ok=y["accepted"] and ref["instruction_supported"] and r["issued"]==r["simulated"]
            require(ok==r["accepted"],"Acceptance changed")
            trials[uid]=r
            jobs[uid]=j
    def calibration(models,rows,train):
        for model,group in zip(models,rows,strict=True):
            for r in group:
                require(r==trials[r["id"]] and jobs[r["id"]]["model"]==model,"Calibration row changed")
        return choose(models,rows,train)
    designs=load(folder/"proposals.json")
    for k,d in f["folds"].items():
        train=p["splits"][k]["calibration"]
        require(d["models"]==[{}]+check_plan(designs[k])["models"] and d["calibration"]==train,"Candidate set changed")
        ix=calibration(d["models"],d["calibration_rows"],train)
        require(ix==d["selected"] and d["model"]==d["models"][ix],"Winner changed")
    test=load(folder/"stages/heldout.json")["rows"]
    require(len(test)==38 and len(trials)==65,"Missing trials")
    for r in test:
        name=r["id"].split("-")[1]
        k=name[1:] if name.startswith("k") else "3"
        require(jobs[r["id"]]["model"]==f["folds"][k]["model"],"Test model changed")
    bank=load(folder/"bank/freeze.json")
    for k in ("1","2","3"):
        rr=[g[:int(k)] for g in bank["calibration"]]
        ix=calibration(f["folds"]["1"]["models"],rr,p["order"][:int(k)])
        require(ix==bank["selected"][k]==f["folds"]["1"]["selected"],"Shared bank differs")
    reused=[r for r in test if r["episode"] in p["common_test"] and r["id"].startswith("test-k1-")]
    sets=panels(p,f,test,{k:reused for k in ("1","2","3")})
    result=[summary(*s) for s in sets]
    require(result==load(folder/"report/results.json")["summary"],"Summary mismatch")
    print("Verified 65 archived measurements, three independent Codex proposals and all reported panels.")
    for s in result:
        print(f"{s['group']:14s} K={s['k']}   pass {s['accepted']}/{s['episodes']}   CRF {s['crf_mean']:.3f}")
    return result


if __name__=="__main__":
    check()
