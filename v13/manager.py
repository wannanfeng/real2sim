"""Object-oriented repair policy. Outcomes and scene changes live in separate records."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from experiments.io import load,plain,sha,digest
from v11 import priors,environment
from v11.metric import check
from v12 import pose
from . import lab,calibration,operators,selection,advisor


def diagnose(result):
    r=result["review"]
    stages=result["graph"]["stages"]
    causes=[]
    for key in ("initial","inventory","settled","collision"):
        for x in r["gates"][key]["rows"]:
            if x["status"]!="pass":
                causes.append(dict(stage="F0",object=x["object"],status=x["status"],issue=x["reason"],
                    route="construction" if key in ("inventory","collision") else "registration",section=key))
    for e in result["graph"]["events"]:
        for phase in e["phases"]:
            if phase["status"]=="pass":continue
            causes.append(dict(stage=e["stage"],object=e["object"],status=phase["status"],issue=e["reason"],
                route="reobserve" if phase["status"]=="unknown" else "contact and support",phase=phase["id"]))
    if result["probe"]["status"]!="pass":
        causes.append(dict(stage="integration",object="solver",issue="Check numerical reproducibility",
                           route="solver",status=result["probe"]["status"]))
    return dict(issues=causes,stages=stages,first_failure=result["graph"]["first_failure"],
                blocked_evidence=result["graph"]["coverage_gaps"],source_recheck=r["reobservation"].get("attempts",[]))


def world(config):
    """Transfer a world and a source-only placement rule. Never transfer training XY poses."""
    return dict(recipe=config["recipe"],model=config["environment"]["model"],policy=config["policy"],
                calibration=config["calibration"])


def standard(task,ep,frozen):
    env=lab.reset(task,ep,frozen["model"])
    fit=frozen["calibration"]
    if frozen["policy"]!="original" and fit:
        opts=calibration.propose(task,ep,env,fit)
        if opts:env=opts[-1] if frozen["policy"]=="calibrated" else opts[0]
    return env


def freeze_rule(task,ep,config):
    # Shared residuals are always measured relative to the same F0-only
    # initial registration algorithm. No per-episode target pose is transferred.
    frozen=world(config)
    initial=standard(task,ep,frozen)
    env=config["environment"]
    frozen["table_delta_mm"]=env["table_mm"]-initial["table_mm"]
    frozen["offsets"]=[[a[0]-b[0],a[1]-b[1],(a[3]-b[3]+180)%360-180]
        for a,b in zip(env["layout"],initial["layout"],strict=True)]
    return frozen


def transfer(task,ep,frozen):
    env=standard(task,ep,frozen)
    env["table_mm"]+=frozen["table_delta_mm"]
    for x,(dx,dy,da) in zip(env["layout"],frozen["offsets"],strict=True):
        x[0]+=dx
        x[1]+=dy
        x[3]+=da
    env["evidence"]="Frozen task registration on the new F0 with a single shared set of static residuals."
    environment.validate(task,ep,env)
    return lab.configuration(env,frozen["calibration"],frozen["recipe"],frozen["policy"])


def identical(a,b):
    from math import isclose
    x,y=a["environment"],b["environment"]
    return (world(a)==world(b) and isclose(x["table_mm"],y["table_mm"],abs_tol=1e-7)
            and all(isclose(m,n,abs_tol=1e-7) for u,v in zip(x["layout"],y["layout"],strict=True)
                    for m,n in zip(u,v,strict=True)))


def summarize_history(decision):
    return {k:decision[k] for k in ("operator","reason","promoted","before","after")}


def retreat(baseline,proposal,fraction):
    if fraction not in (.8,.6) or set(baseline)!=set(proposal):raise ValueError("Unregistered backtracking step")
    result=deepcopy(proposal)
    for ep,c in result.items():
        original=baseline[ep]
        if world(c)!=world(original):raise ValueError("Change only the support and source-derived reset")
        z0=original["environment"]["table_mm"]
        z1=c["environment"]["table_mm"]
        c["environment"]["table_mm"]=round(z0+fraction*(z1-z0),6)
        c["environment"]["evidence"]="Preserve approved F0 landmarks and backtrack the training-only height after physical regression."
        environment.validate(17,ep,c["environment"])
    return result


class Manager:
    def __init__(self,controller,model=None,timeout=300):
        self.lab=controller
        self.p=controller.plan
        self.task=controller.task
        self.decisions=[]
        self.selected={}
        self.worlds={}
        self.stack=ExitStack()
        self.adviser=advisor.Adviser(controller,self.stack,model,timeout)

    def base(self,ep):
        return self.p.get("start_env") or lab.reset(self.task,ep,priors.default(self.p["physical_prior"]))

    def issue(self,owner,round_no,configs,operator,split="calibration"):
        jobs=[]
        for ep,c in configs.items():
            tid=f"{owner}-r{round_no:02d}-ep{ep}"
            jobs.append((tid,ep,split,owner,operator,c))
        ids=self.lab.batch(jobs)
        for tid in ids:
            self.lab.record(f"reviews/{tid}/diagnosis.json",diagnose(self.lab.results[tid]))
        return ids

    def compare(self,owner,active,candidate,operator):
        d=selection.compare(owner,active,candidate,self.lab.results,operator)
        self.decisions.append(d)
        self.lab.record(f"decisions/{candidate[0]}.json",d)
        if self.lab.live:print("PROMOTE" if d["promoted"] else "ROLLBACK",operator,candidate,
                           d["reason"],len(d["regressions"]),flush=True)
        return candidate if d["promoted"] else active

    def fit(self,owner):
        eps=self.p["roles"][owner]
        envs={e:self.base(e) for e in eps}
        manifests=[calibration.fit(self.task,e,v) for e,v in envs.items()]
        fit=manifests[0] if len(eps)==1 else calibration.combine(manifests)
        self.lab.record(f"models/{owner}/support.json",dict(inputs=manifests,bound=fit))
        start={e:lab.configuration(env,fit) for e,env in envs.items()}
        # The camera transform is fit once on source data and then held fixed
        # across all candidates. Retain the pre-correction measurements too.
        for e,env in envs.items():
            self.lab.record(f"models/{owner}/initial-{e}.json",dict(raw=pose.evaluate(self.task,e,env),
                            checked=calibration.evaluate(self.task,e,env,fit)))
        active=self.issue(owner,0,start,"baseline")
        seen={lab.fingerprint(c) for c in start.values()}
        attempted=Counter()
        rejected=[]
        history=[]
        trial=0
        # A local pose trust region cannot close a large, consistent reach deficit.
        # This initial proposal uses only this role's data. It consumes a separate,
        # predeclared bootstrap slot, and has to pass the same rollback checks.
        if self.p["budget"] and self.task==17:
            from .support_search import propose
            option=propose(self.task,eps,start,[self.lab.results[x] for x in active])
            if option:
                configs,evidence=option
                self.lab.record(f"models/{owner}/support-search.json",evidence)
                trial+=1
                ids=self.issue(owner,trial,configs,"support_search")
                active=self.compare(owner,active,ids,"support_search")
                history.append(self.decisions[-1])
                seen.update(lab.fingerprint(c) for c in configs.values())
                # A safer candidate must still improve the failed reach window.
                # Failed parents stay in the record and never initialize a later
                # object pose. Contract a shared support change for all episodes.
                for fraction in (.8,.6):
                    parent=self.decisions[-1]
                    if parent["promoted"] or not parent["regressions"]:break
                    if not any(b["events"]>a["events"] for a,b in zip(
                            parent["before"],parent["after"],strict=True)):break
                    conservative=retreat(start,configs,fraction)
                    if not all(calibration.evaluate(self.task,e,c["environment"],fit)["status"]=="pass"
                               for e,c in conservative.items()):continue
                    trial+=1
                    self.lab.record(f"models/{owner}/backtrack-{trial}.json",dict(
                        fraction=fraction,from_candidate=ids,protected_regressions=parent["regressions"],
                        reason="Keep the pose anchors and reduce load on the common supporting surface."))
                    ids=self.issue(owner,trial,conservative,"backtrack")
                    active=self.compare(owner,active,ids,"backtrack")
                    history.append(self.decisions[-1])
                    seen.update(lab.fingerprint(c) for c in conservative.values())
        if len(eps)>1:
            # Each master owns a distinct calibration-only panel. Cross-replay
            # every expert proposal as a single shared model on the same panel.
            for i in range(len(eps)):
                expert=self.worlds[f"expert-{i+1}"]
                shared=dict(expert,calibration=fit)
                try:candidate={e:transfer(self.task,e,shared) for e in eps}
                except ValueError:
                    self.lab.record(f"models/{owner}/ineligible-expert-{i+1}.json",dict(shared=shared,reason="Incompatible transfer bounds"))
                    continue
                if all(lab.fingerprint(c) in seen for c in candidate.values()):continue
                trial+=1
                ids=self.issue(owner,trial,candidate,"cross")
                active=self.compare(owner,active,ids,"cross")
                history.append(self.decisions[-1])
                seen.update(lab.fingerprint(c) for c in candidate.values())
        for step in range(self.p["budget"]):
            data=[self.lab.results[i] for i in active]
            if all(r["row"]["verdict"]["accepted"] for r in data):break
            incumbent={x["row"]["episode"]:x["row"]["config"] for x in data}
            options=[]
            for ep,r in zip(eps,data,strict=True):
                for item in operators.choices(self.task,ep,r,self.p["physical_prior"],seen):
                    item["episode"]=ep
                    # A master may only change shared physical parameters if
                    # every recording supplies the prerequisite evidence.
                    if item["operator"]=="dynamics" and any(
                         not operators.eligible_response(a,item["affected"],item["evidence"]["arm"])
                         for a in data):continue
                    options.append(item)
            # An individually rejected geometry or registration may be tested
            # together, but the incumbent remains the rollback baseline.
            if len(eps)==1:
                for combo in operators.combinations(self.task,rejected,data[0],seen):
                    combo["episode"]=eps[0]
                    options.append(combo)
            for item in options:
                proposed=item["config"]
                if item["operator"] in ("register","local_pose","contact_pose","sweep","combined"):
                    if len(eps)>1:
                        try:
                            common=freeze_rule(self.task,item["episode"],proposed)
                            item["panel"]={str(e):transfer(self.task,e,common) for e in eps}
                        except ValueError:item["ineligible"]=True
            options=[item for item in options if not item.get("ineligible")]
            if not options:break
            def order(x):
                k=x["operator"]
                priorities={"sweep":-1,"register":0,"geometry":1,"contact_pose":2,"solver":3,"combined":4,"flex_structure":5,"flex":6,"local_pose":7,"dynamics":8}
                return attempted[k],priorities[k],x["episode"]
            options.sort(key=order)
            trial+=1
            pos=self.adviser.choose(owner,data,options,history)
            selected=options[pos]
            op=selected["operator"]
            attempted[op]+=1
            record=dict(current=active,selected=pos,options=options)
            self.lab.record(f"models/{owner}/menu-{trial}.json",record)
            proposal=selected["config"]
            configs=deepcopy(incumbent)
            if "panel" in selected:
                configs={int(k):v for k,v in selected["panel"].items()}
            elif op in ("register","local_pose","contact_pose","sweep","combined"):
                configs[selected["episode"]]=proposal
            else:
                for c in configs.values():
                    c["recipe"]=deepcopy(proposal["recipe"])
                    c["environment"]["model"]=deepcopy(proposal["environment"]["model"])
            check(len({digest([c["recipe"],c["environment"]["model"]]) for c in configs.values()})==1,
                  "World changed between demonstrations")
            seen.update(lab.fingerprint(c) for c in configs.values())
            ids=self.issue(owner,trial,configs,op)
            active=self.compare(owner,active,ids,op)
            history.append(self.decisions[-1])
            if not self.decisions[-1]["promoted"]:rejected.append(selected)
        self.selected[owner]=active
        best=[self.lab.results[x]["row"]["config"] for x in active]
        shared=freeze_rule(self.task,eps[0],best[0])
        for ep,c in zip(eps,best,strict=True):
            check(identical(transfer(self.task,ep,shared),c),"Refusing to freeze an untested common rule")
        self.worlds[owner]=shared
        for tid,config in zip(active,best,strict=True):
            self.lab.record(f"selected/{tid}.json",dict(task=self.task,episode=self.lab.results[tid]["row"]["episode"],
                trajectory=self.lab.results[tid]["row"]["command_sha256"],config=config))
        self.lab.record(f"models/{owner}/selection.json",dict(trials=active,world=shared,
            changes=[summarize_history(x) for x in history],
            accepted=all(self.lab.results[x]["row"]["verdict"]["accepted"] for x in active)))

    def run(self):
        p=self.p
        with self.stack:
            if p["mode"]=="replay":
                ep=p["calibration"][0]
                fixed=p["fixed"]
                self.selected["registered"]=self.issue("registered",0,{ep:fixed},"fixed","replay")
                self.worlds["registered"]=world(fixed)
            else:
                for owner in p["roles"]:self.fit(owner)
        if self.lab.live:
            from .cli import verify_protocol
            check(verify_protocol(self.lab.root)==p,"Pre-freeze evidence changed")
        freeze=dict(protocol=sha(self.lab.root/"protocol.json"),models=self.worlds,
                    selected=self.selected,calls=self.adviser.calls,decisions=digest(self.decisions),
                    calibration=digest(self.lab.rows))
        self.lab.record("freeze.json",freeze)
        self.lab.lock=sha(self.lab.root/"freeze.json")
        jobs=[]
        for k in reversed(p["shots"]):
            owner="expert-1" if k==1 else f"master-{k}"
            for ep in p["panels"][str(k)]:
                jobs.append((f"test-k{k}-ep{ep}",ep,"test",f"k{k}","frozen",
                            transfer(self.task,ep,self.worlds[owner])))
        self.lab.record("testing-started.json",dict(freeze=self.lab.lock,jobs=jobs))
        self.lab.batch(jobs)
        check(sha(self.lab.root/"freeze.json")==self.lab.lock,"Frozen configuration changed")
        summary=plain(dict(version=p["version"],task=self.task,mode=p["mode"],rows=self.lab.rows,
                 decisions=self.decisions,selected=self.selected,models=self.worlds,freeze=self.lab.lock,
                 calls=self.adviser.calls,panels=p["panels"]))
        self.lab.record("summary.json",summary)
        return summary
