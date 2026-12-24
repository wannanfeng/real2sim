"""Measured-state runner with source-based scene and process gates.

The v11 code and old protocols stay intact. Only v12 protocols register the
new inspection sources, worker capture, decisions, and modeling feedback.
"""
from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys

from experiments.io import ROOT,load,write,plain,sha
from v11 import driver as core, priors, registration, metric
from v11.driver import schedule, TASKS, check
from .worker import adapter
from . import quality, video

VERSION="EvidenceReplay-12"
BASE=Path(__file__).resolve().parent

FEEDBACK="""Review the scene evidence in quality_feedback first. Every nonpassing gate blocks acceptance.
Treat signed F0 residuals as predicted minus observed. Their mm conversion assumes a plane and calibrated cameras.
If views disagree, preserve uncertainty and propose conservative static registration hypotheses only. Never move
the robot, enlarge assets, alter filters or teleport objects. Obey every locked parameter. If a collider fails,
request source-based adapter repair in the rationale. The permitted reset parameters cannot fix a wrong hull.
Protect the verified prefix and all nearby, previously placed and non-target objects. Diagnose the earliest
failed interaction using contact sides, surface location, slip, clearance, support and release. A camera occlusion
is unknown. Record a falsifiable prediction for the next run. A high CRF alone cannot settle these checks."""

SELECTION="Full passes, worst prerequisite coverage, protected checks, normalized registration error, continuous event prefix and CRF. Retain rejected candidates only for diagnosis."


def pins():
    files=[*BASE.glob("*.py"),BASE/"landmarks.json",ROOT/"pipeline.py",ROOT/"scripts/real2sim/yam.py",
           ROOT/"scripts/real2sim/station.json",ROOT/"scripts/real2sim/cameras.json",
           ROOT/"scripts/flex39c/measure39.py",ROOT/"scripts/flex39c/station39.json",
           ROOT/"v11/fit_hang.py",ROOT/"v11/fit_watch.py"]
    return {str(f.relative_to(ROOT)):sha(f) for f in sorted(files)}


def configuration(root,task,shots,known=None,collect=False,only=None,labels=None,reset=None,focus=None,deep=False):
    plan=core.configuration(root,task,shots,known,collect,only,labels,reset,focus)
    plan.update(version=VERSION,selection=SELECTION,quality=plain(quality.RULES))
    plan["code"].update(pins())
    for key,row in plan["evidence"].items():
        ep=int(key)
        path=root/"tracks"/f"{ep}.json"
        if collect or deep:
            observed=video.collect(task,ep,adapter(task).case(ep),load(root/"evidence"/path.name))
            if collect and not path.exists():write(path,observed)
            check(load(path)==observed,"Source image track changed")
        row["visual_sha256"]=sha(path)
    return plan


class Isaac(core.Isaac):
    """Keep the original protocol, but require the worker that captures cooked hulls."""
    def __enter__(self):
        if not (self.box/"ready.json").is_file():
            self.box.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            env.pop("PYTHONPATH",None)
            env.pop("PRESS_DIR",None)
            binary=env.get("ISAAC_PYTHON")
            args=["-u","-m","v12.worker",str(self.box),str(self.task),str(self.gpu),str(self.timeout)]
            activate=ROOT.parent/"RoboLab/activate_robolab.sh"
            if not binary and activate.is_file():
                cmd=["bash","-c",'set -e; source "$1"; cd "$2"; shift 2; exec python "$@"',
                     "isaac",str(activate),str(ROOT)]+args
            else:cmd=[binary or sys.executable]+args
            with (self.box/"kit.log").open("xb") as out:
                self.proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            self.wait(self.box/"ready.json")
        info=load(self.box/"ready.json")
        check(info["task"]==self.task and info["worker"]==sha(BASE/"worker.py") and
              not (self.box/"stop").exists() and Path("/proc",str(info["pid"])).exists(),"Wrong or inactive simulator")
        self.index=len(list(self.box.glob("query-*.json")))
        check(len(list(self.box.glob("reply-*.json")))==self.index,"Outstanding solver job")
        return self


def preference(verdicts):
    rank=metric.rank(verdicts)
    if rank is None:return None
    q=[v["quality"] for v in verdicts]
    upstream=min(s["passed_prerequisites"] for s in q)
    pose_penalty=max(s["registration_loss"] if s["registration_loss"] is not None else 1e6 for s in q)
    # Compare only within the same episode set. Unknown cases cannot win by
    # hiding observations. A measured miss and an unobserved hit both block.
    cleared=sum(s["counts"][k].get("pass",0) for s in q for k in ("initial","inventory","settled","collision"))
    prefix=min(s["passed_event_prefix"] for s in q)
    covered=sum(s["counts"][k].get("pass",0) for s in q for k in ("interaction","tracking"))
    return (rank[0],upstream,cleared,-pose_penalty if upstream<4 else 0.,prefix,covered,rank[1],rank[2])


def guarded_choice(groups):
    """Accept an improvement only when all previously passed object checks survive."""
    incumbent=None
    best=None
    regressions=[]
    for i,group in enumerate(groups):
        candidate=preference(group)
        if candidate is None:continue
        if best is not None:
            lost=[sorted(set(a["quality"]["protected"])-set(b["quality"]["protected"]))
                  for a,b in zip(groups[incumbent],group,strict=True)]
            if any(lost):
                regressions.append(dict(index=i,against=incumbent,lost=lost))
                continue
        if best is None or candidate>best:
            incumbent=i
            best=candidate
    check(incumbent is not None,"No structurally valid candidate")
    return incumbent,regressions


def restrict_seed(prior,m):
    """A geometry seed is an F0 hypothesis only, even if an old fitter supplied a material change."""
    original={k:m[k] for k in prior["registration"]["physics"]}
    effective={k:prior["parameters"][k]["default"] for k in original}
    m.update(effective)
    priors.validate(prior,m)
    return dict(proposed=original,effective=effective)



def constrain(q,feedback):
    """Validate proposals against actual locks, not a natural-language request."""
    q["scene_review_instructions"]=FEEDBACK
    q["quality_feedback"]=feedback
    chosen=q["best"]
    if any(feedback[r]["passed_prerequisites"]<4 for r in chosen["trials"]):
        q["priors"]=deepcopy(q["priors"])
        for k in q["priors"]["registration"]["physics"]:
            q["priors"]["parameters"][k].update(locked=True,default=chosen["model"][k])
        q["repair_scope"]="F0 only. Physical coefficients locked until pose and construction pass."
    else:
        q["repair_scope"]="Bounded reset and physical parameters. Recheck all earlier stages."
    return q


class Run(core.Run):
    def check_inputs(self):
        p=self.p
        check(sha(self.root/"protocol.json")==load(self.root/"registration.json")["protocol"],"Registration changed")
        check(p==load(self.root/"protocol.json") and p["version"]==VERSION and p["quality"]==plain(quality.RULES),
              "Changed protocol or quality gates")
        check(self.prior==load(self.root/"priors.json"),"Different calibration bounds")
        # Rebuild the complete inherited protocol including source and telemetry pins.
        check(p==configuration(self.root,self.task,p["shots"],p["known"],only=p.get("fixed_episodes"),
            labels=p["physical_reference"],reset=p["reset"],focus=p.get("focus"),deep=self.deep),
              "Source, implementation, evidence or protocol changed")

    def record(self,path,data):
        if Path(path).name=="verdict.json":
            # v11's original score is retained verbatim as a separate receipt.
            path=Path(path).with_name("crf.json")
        if str(path)=="summary.json":data["version"]=VERSION
        super().record(path,data)

    def solve(self,j,service):
        name,ep,m,split,owner=j
        check(bool(self.lock)==(split in ("test","control","replay")),"Out of order")
        priors.validate(self.prior,m)
        base=self.cases[ep]["reset_layout"]
        env=self.p["reset"]
        if env is None:
            env=(registration.decode(self.prior,base,m,
                     "Bounded, constant calibration from the authorized measured FK windows and camera observations. See the agent parameter receipts.")
                 if "registration" in self.prior else
                 dict(model=m,layout=base,table_mm=0.,evidence="Nominal registered F0 layout without pose corrections."))
        folder=self.root/"runs"/name
        before=self.root/"preflight"/(name+".json")
        ready=quality.before(self.task,ep,env)
        self.record(before,ready)
        if self.live:print("PREFLIGHT",name,ready["mode"],ready["initial"]["status"],ready["inventory"]["status"],flush=True)
        row=super().solve(j,service)
        if row["verdict"].get("error"):return row
        check("asset-cooked.json" in load(folder/"receipt.json")["solver"]["traces"],"Missing cooked-geometry receipt")
        visual=load(self.root/"tracks"/f"{ep}.json")
        review=quality.inspect(self.task,ep,row["environment"],folder,self.cases[ep],visual,ready)
        self.record(folder/"quality.json",review)
        verdict=quality.apply(row["verdict"],review["summary"])
        row.update(verdict=verdict,quality_sha256=sha(folder/"quality.json"),preflight_sha256=sha(before))
        super().record(folder/"verdict.json",verdict)
        if self.live:print("SCENE",name,verdict["status"],review["summary"]["sections"],flush=True)
        return row

    def fit_jobs(self,requests):
        # The v11 bootstrap shares the same model dictionary with its pool.
        # Apply locks before caching, selection or cross-recording transfer.
        requests=list(requests)
        for label,eps,m,split,who in requests:
            if split=="geometry":
                limits=restrict_seed(self.prior,m)
                self.record(f"agents/{who}/{label}-physics.json",limits)
        return super().fit_jobs(requests)

    def question(self,name,turn,pool,history):
        q=super().question(name,turn,pool,history)
        feedback={}
        for ep in self.p["roles"][name]:
            for model in pool:
                row=self.get(ep,model)
                if row["verdict"].get("error"):continue
                check(row["split"] not in ("test","replay","control"),"Test feedback forbidden")
                review=load(self.root/"runs"/row["id"]/"quality.json")
                feedback[row["id"]]=quality.feedback(review)
        return constrain(q,feedback)

    def select(self,eps,pool):
        grades=[[self.get(ep,m)["verdict"] for ep in eps] for m in pool]
        i,lost=guarded_choice(grades)
        rank=metric.rank(grades[i])
        return dict(index=i,model=pool[i],passes=rank[0],mean=rank[1],minimum=rank[2],
                    regressions=[dict(index=r["index"],against=r["against"],lost=[x[:6] for x in r["lost"]]) for r in lost],
                    qualified=rank[0]==len(eps),trials=[self.get(ep,pool[i])["id"] for ep in eps])
