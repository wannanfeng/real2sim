"""Outer controller for nested Real2Sim studies. No task-specific parameter selection here."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import re

from experiments.io import ROOT, load, write, digest, sha
from experiments.metric import score
from .contract import validate_inputs, choose, inventory, validate_model, check_plan, RULE, SCRIPTS
from .sampling import panel

VERSION="R2S-Nested-1"
FOLDS=(1,2,3)
ALTERNATIVES=3


def note(root, stage, **details):
    with (root/"events.jsonl").open("a",encoding="utf-8") as log:
        log.write(json.dumps(dict(time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                                   stage=stage,**details),allow_nan=False)+"\n")
    print(stage,details,flush=True)


def init(root):
    p=validate_inputs(root)
    plan=dict(version=VERSION,task=17,split=p,allocation=sha(root/"allocation.json"),
              evidence=sha(root/"evidence.json"),code=inventory(),controls="replay",
              proposal_limit=ALTERNATIVES,primary_k=3,other_k=[1,2],
              extra_controls_k3=["direct","measured"],ranking=RULE,
              test_policy="Run all intended test rows exactly once after all folds are frozen. No test-driven repair.",
              source_policy="CRF uses recorded attempts. Unsupported instruction events block full acceptance. Never drop the episode.")
    write(root/"protocol.json",plan)
    write(root/"registration.json",dict(protocol_sha256=sha(root/"protocol.json")))
    note(root,"registered",receipt=sha(root/"protocol.json"),primary=p["splits"]["3"])
    return plan


def verify_plan(root):
    plan=load(root/"protocol.json")
    if (sha(root/"protocol.json")!=load(root/"registration.json")["protocol_sha256"]
            or plan["version"]!=VERSION or plan["code"]!=inventory()
            or plan["allocation"]!=sha(root/"allocation.json") or plan["split"]!=validate_inputs(root)
            or plan["evidence"]!=sha(root/"evidence.json")):
        raise ValueError("Study inputs, protocol or implementation changed after registration")
    return plan


def item(label, ep, model, control="replay", visual=False):
    run=f"{label}-ep{ep}"
    if not re.fullmatch("[a-z0-9-]+",run):
        raise ValueError("Invalid trial identifier")
    return dict(id=run,episode=ep,model=validate_model(model),control=control,visual=visual)


def inspect(root, record, item):
    if record["id"]!=item["id"]:
        raise ValueError("Unexpected solver response")
    ep=item["episode"]
    dst=root/"runs"/item["id"]
    if record.get("error"):
        return dict(id=item["id"],episode=ep,error=record["error"],accepted=False,score=0.,coverage=0.)
    if (record["episode"]!=ep or record["model_sha256"]!=digest(item["model"])
            or record["score_sha256"]!=sha(dst/"score.json")
            or record["observation_sha256"]!=sha(dst/"observation.json")):
        raise ValueError("Solver receipt mismatch")
    ref=load(root/"packets"/str(ep)/"reference.json")
    data=load(dst/"observation.json")
    r=score(ref,data)
    if r!=load(dst/"score.json"):
        raise ValueError("Independent rescore mismatch")
    d=r["diagnostics"]
    cfg=load(dst/"config.json")
    expected=load(SCRIPTS/"world.json")
    expected.update(item["model"])
    if (cfg["params"]!=expected or cfg["layout"]!=load(root/"packets"/str(ep)/"layout.json")
            or cfg["adapter"]!=load(SCRIPTS/"demo.json") or cfg["mode"]!=item["control"]
            or sha(dst/"config.json")!=d["params_sha256"]
            or d["obs_sha256"]!=ref["obs_sha256"]
            or any(sha(dst/f)!=h for f,h in d["source"].items())):
        raise ValueError("Calibration, assets or measurements changed")
    v=data["values"]
    actual=v["sequence"]
    declared=ref["instruction_sequence"]
    observed=next(x["target"] for x in ref["goal"] if x["id"]=="sequence")
    return dict(id=item["id"],episode=ep,control=item["control"],error=None,score=r["score"],
                physical_pass=r["accepted"],accepted=r["accepted"] and ref["instruction_supported"] and actual==declared,
                source_complete=ref["instruction_supported"],coverage=r["coverage"],invalid=r["invalid"],
                failed=r["failed"]+r["missing"]+([] if ref["instruction_supported"] else ["unsupported_instruction"]),
                contact_f1=r["contact_f1"],response=r["response"],base_drift_mm=v["max_base_drift_mm"],
                issued=declared, observed=observed, simulated=actual,
                command_sha256=d["command_sha256"],tcp_peak_mm=d["tcp_peak_mm"],tcp_rms_mm=d["tcp_rms_mm"],
                outcome_sha256=record["score_sha256"],seconds=record["elapsed_s"])


class Service:
    """Single long-lived Kit process. One independently constructed world per trial."""
    def __init__(self, root, gpu, timeout, attach=None):
        self.root,self.gpu,self.timeout=root,gpu,timeout
        self.box=attach
        self.proc=None

    def wait(self, file, timeout):
        end=time.monotonic()+timeout
        while not file.exists():
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"Isaac exited, see {self.box/'kit.log'}")
            if time.monotonic()>=end:
                raise TimeoutError(str(file))
            time.sleep(.5)

    def __enter__(self):
        import tempfile
        if self.box is None:
            self.box=Path(tempfile.mkdtemp(dir=self.root,prefix="worker-"))
            cmd=["-u","-m","multidemo.physx",str(self.root),str(self.box),str(self.gpu),str(self.timeout)]
            env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
            env.pop("PYTHONPATH",None)
            env.pop("PRESS_DIR",None)
            init_script=ROOT.parent/"RoboLab/activate_robolab.sh"
            if env.get("ISAAC_PYTHON"):
                cmd=[env["ISAAC_PYTHON"]]+cmd
            elif init_script.exists():
                cmd=["bash","-c",'set -e; source "$1"; cd "$2"; shift 2; exec python "$@"',
                     "sim",str(init_script),str(ROOT)]+cmd
            else:
                cmd=[sys.executable]+cmd
            with (self.box/"kit.log").open("xb") as stream:
                self.proc=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env,
                                           start_new_session=True)
        if not self.box.is_relative_to(self.root) or (self.box/"stop").exists():
            raise ValueError("Inactive study worker")
        self.wait(self.box/"ready.json",self.timeout)
        self.index=len(list(self.box.glob("request-*.json")))
        note(self.root,"simulator_ready",worker=self.box.name,**load(self.box/"ready.json"))
        return self

    def __exit__(self,*exc):
        if self.proc:
            (self.box/"stop").touch()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=30)

    def run(self, label, jobs):
        if not jobs or len({j["id"] for j in jobs})!=len(jobs):
            raise ValueError("Missing or duplicate trial")
        if any((self.root/"runs"/j["id"]).exists() for j in jobs):
            raise FileExistsError("This trial was already attempted. Preserve its output.")
        k=self.index
        req=self.box/f"request-{k}.json"
        tmp=self.box/f".request-{k}"
        note(self.root,"stage_started",label=label,jobs=[j["id"] for j in jobs])
        write(tmp,dict(label=label,jobs=jobs))
        tmp.rename(req)
        result=self.box/f"result-{k}.json"
        self.wait(result,self.timeout)
        reply=load(result)
        self.index+=1
        if reply["request_sha256"]!=sha(req):
            raise ValueError("Request changed during execution")
        rows=[inspect(self.root,r,j) for r,j in zip(reply["jobs"],jobs,strict=True)]
        write(self.root/"stages"/(label+".json"),dict(jobs=jobs,records=reply["jobs"],rows=rows))
        note(self.root,"stage_finished",label=label,completed=len(rows),
             errors=sum(bool(r.get("error")) for r in rows))
        return rows


def baseline(root, sim):
    p=verify_plan(root)["split"]
    rows=sim.run("baseline",[item("base",e,{}) for e in p["order"][:3]])
    if any(r["error"] or r["invalid"] or r["coverage"]<1 for r in rows):
        raise RuntimeError("Calibration evidence or asset gate failed")
    from .author import issue
    for k in FOLDS:
        issue(root,k,rows[:k])
    note(root,"author_requested",folds=list(FOLDS))


def authorize(root, backend, model, seconds):
    from .author import proposals
    verify_plan(root)
    plans=proposals(root,backend,model,seconds)
    for plan in plans.values():
        check_plan(plan)
        if len(plan["models"])!=ALTERNATIVES:
            raise ValueError("Unequal proposal budget")
    write(root/"proposals.json",plans)
    note(root,"model_proposals_sealed",backend=backend,sha256=sha(root/"proposals.json"))


def fit(root, sim):
    p=verify_plan(root)["split"]
    base=load(root/"stages/baseline.json")["rows"]
    designs=load(root/"proposals.json")
    frozen={}
    for k in FOLDS:
        train=p["splits"][str(k)]["calibration"]
        pool=[{}]+check_plan(designs[str(k)])["models"]
        if len(pool)!=1+ALTERNATIVES:
            raise ValueError("Incorrect proposal budget")
        results=[base[:k]]
        for ix,m in enumerate(pool[1:],1):
            label=f"fit-k{k}-m{ix}"
            rows=sim.run(label,[item(label,ep,m) for ep in train])
            for r,b in zip(rows,base[:k]):
                if not r["error"] and r["command_sha256"]!=b["command_sha256"]:
                    raise ValueError("Physical search changed the robot commands")
            results.append(rows)
        selected=choose(pool,results,train)
        frozen[str(k)]=dict(calibration=train,selected=selected,model=pool[selected],
                            models=pool,calibration_rows=results)
        note(root,"fold_selected",k=k,index=selected,training=train)
    verify_plan(root)
    freeze=dict(folds=frozen,protocol_sha256=sha(root/"protocol.json"),
                proposals_sha256=sha(root/"proposals.json"),rule=RULE)
    write(root/"freeze.json",freeze)
    receipt=sha(root/"freeze.json")
    write(root/"freeze-receipt.json",dict(sha256=receipt))
    note(root,"all_models_frozen",receipt=receipt)


def verify_freeze(root,expected=None):
    p=verify_plan(root)["split"]
    receipt=sha(root/"freeze.json")
    if receipt!=load(root/"freeze-receipt.json")["sha256"] or (expected and receipt!=expected):
        raise ValueError("Freeze receipt mismatch")
    f=load(root/"freeze.json")
    if (f["protocol_sha256"]!=sha(root/"protocol.json") or f["proposals_sha256"]!=sha(root/"proposals.json")
            or sorted(f["folds"])!=["1","2","3"]):
        raise ValueError("Broken freeze chain")
    plans=load(root/"proposals.json")
    for k,d in f["folds"].items():
        train=p["splits"][k]["calibration"]
        if (d["calibration"]!=train or d["models"]!=[{}]+plans[k]["models"]
                or d["selected"]!=choose(d["models"],d["calibration_rows"],train)
                or d["model"]!=d["models"][d["selected"]]):
            raise ValueError("Invalid frozen selection")
    return p,f


def evaluate(root,sim,expected=None):
    p,f=verify_freeze(root,expected)
    jobs=[]
    for k in (3,2,1):
        for ep in p["splits"][str(k)]["test"]:
            jobs.append(item(f"test-k{k}",ep,f["folds"][str(k)]["model"],visual=k==3))
    for control in ("direct","measured"):
        for ep in p["common_test"]:
            jobs.append(item("control-"+control,ep,f["folds"]["3"]["model"],control))
    if (root/"testing-started.json").exists():
        raise FileExistsError("This study already opened the test phase")
    write(root/"testing-started.json",dict(receipt=sha(root/"freeze.json"),jobs=jobs))
    rows=sim.run("heldout",jobs)
    verify_freeze(root,expected)
    from tools.study_report import save_report
    save_report(root,rows)
