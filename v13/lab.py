"""Source-locked experiment execution. This is the only communication with Isaac."""
from copy import deepcopy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from experiments.io import ROOT, load,write,plain,sha,digest
from v11 import metric,priors,environment
from v11.driver import compare_reextraction, receipt
from v11.worker import adapter
from v11.metric import check
from v12 import quality, assets, interaction,tracking
from . import build, calibration, construction, graph, graph_observation, solver


def reset(task,ep,model):
    return dict(layout=environment.baseline(task,ep),table_mm=0.,model=deepcopy(model),
                evidence="Source reference before automated calibration.")


def configuration(env,fit=None,recipe=None,policy="original"):
    return plain(dict(environment=env,calibration=fit,recipe=recipe or {"solver":{},"build":{}},policy=policy))


def fingerprint(c):
    env=c["environment"]
    return digest({k:env[k] for k in ("model","table_mm","layout")}|dict(recipe=c["recipe"],fit=c["calibration"]))


def before(task,ep,c):
    env=c["environment"]
    construction.validate(task,c["recipe"])
    environment.validate(task,ep,env)
    initial=calibration.evaluate(task,ep,env,c["calibration"])
    inventory=assets.evaluate(task,ep,env)
    return plain(dict(task=task,episode=ep,environment=digest(env),initial=initial,inventory=inventory,
                      mode="candidate" if initial["status"]==inventory["status"]=="pass" else "diagnostic"))


def inspect(task,ep,c,run,case,visual,pre):
    env=c["environment"]
    check(digest(env)==pre["environment"],"Unregistered preflight")
    settled=calibration.evaluate(task,ep,env,c["calibration"],run)
    collision=build.evaluate(task,ep,env,run,c["recipe"]["build"])
    events=interaction.evaluate(task,ep,env,run)
    matrix=tracking.evaluate(task,ep,env,run,case,visual,events)
    gates=dict(initial=pre["initial"],inventory=pre["inventory"],settled=settled,
               collision=collision,interaction=events,tracking=matrix)
    quality.validate(task,case,gates,visual["real_frames"])
    review=plain(dict(task=task,episode=ep,environment=digest(env),visual=digest(visual),
                      gates=gates,summary=quality.summarize(gates)))
    refined=graph_observation.refine(task,ep,run,visual,review)
    quality.validate(task,case,refined["gates"],visual["real_frames"])
    if task==39:
        from .flexible import sensitivity
        refined["flex_sensitivity"]=sensitivity(task,ep,run)
    registry=graph.evaluate(task,ep,env,run,refined,visual)
    registry["construction"]=c["recipe"]
    return review,refined,registry


def combine(base,review,registry,probe,c):
    verdict=quality.apply(base,review["summary"])
    extra=dict(objects=registry["status"],unit=probe["fixtures"]["status"],numerical=probe["status"])
    if c["calibration"]:
        extra["calibration"]="pass" if all(review["gates"][k].get("registration_applied") for k in ("initial","settled")) else "unknown"
    reasons=["inspection."+k+"."+v for k,v in extra.items() if v!="pass"]
    if reasons:
        verdict.update(accepted=False,failed=verdict["failed"]+reasons)
        if verdict["status"]!="invalid":verdict.update(status="provisional")
    verdict["inspection"]=extra
    return verdict


def verify_files(path,response):
    for name,h in response["traces"].items():
        check(Path(name).name==name and sha(path/name)==h,"Changed physical evidence "+str(path/name))


class Lab:
    """Inspect every stage of a full uninterrupted solve. Cache identical physics only inside a role."""
    def __init__(self,root,p,services=None,deep=False):
        self.root=Path(root)
        self.plan=p
        self.task=p["task"]
        self.services=services
        self.live=bool(services)
        self.deep=deep
        self.rows=[]
        self.results={}
        self.physical={}
        self.manifests={}
        self.checks={}
        self.lock=None

    def record(self,path,obj):
        receipt(self.root/path,plain(obj),self.live)

    def plan_trial(self,name,ep,split,owner,operator,c):
        check(name not in self.results and Path(name).name==name,"Repeated or invalid trial label")
        check((split=="test")==bool(self.lock),"Forbidden solve after freeze")
        check(split=="test" or ep in self.plan["calibration"],"Unassigned calibration source")
        env,rcp=c["environment"],c["recipe"]
        priors.validate(self.plan["physical_prior"],env["model"])
        where=self.root/"reviews"/name
        self.record(where/"environment.json",env)
        self.record(where/"recipe.json",rcp)
        self.record(where/"calibration.json",c["calibration"])
        pre=before(self.task,ep,c)
        self.record(where/"preflight.json",pre)
        # Never cache a held-out action, even if a larger-shot study used the episode for training.
        key=(owner,split,ep,digest(env),digest(rcp))
        run=self.physical.setdefault(key,name)
        trial=dict(id=name,episode=ep,split=split,owner=owner,operator=operator,run=run,config=c)
        if self.live: print("PREFLIGHT",name,pre["mode"],"physics",run,flush=True)
        return trial,pre

    def simulate(self,trial,service):
        ep,c,name=trial["episode"],trial["config"],trial["run"]
        out=self.root/"runs"/name
        probes=self.root/"diagnostics"/name
        env,rcp=c["environment"],c["recipe"]
        if trial["id"]==name:
            if self.live and getattr(self,"reuse",None) and not out.exists() and not probes.exists():
                from .reuse import import_solve
                import_solve(self.root,self.plan,trial,self.reuse)
            for op,dest,parameters in (
                    ("solve",out,dict(environment=env,recipe=rcp)),
                    ("probe",probes,dict(dest=str(probes),factors=self.plan["factors"]))):
                path=self.root/"receipts"/(name+"-"+op+".json")
                if self.live and not path.is_file():
                    if dest.exists():
                        # Preserve an interrupted attempt. Never restart a held-out trial.
                        check(trial["split"]!="test","Incomplete sealed test")
                        import time
                        dest.rename(dest.with_name(name+".incomplete."+str(time.time_ns())))
                    result=service.request(op,ep,out,**parameters)
                    write(path,dict(id=name,episode=ep,task=self.task,operation=op,settings=digest(c),response=result))
                rec=load(path)
                expected=dict(id=name,episode=ep,task=self.task,operation=op,settings=digest(c),response=rec["response"])
                if "imported" in rec:
                    origin=rec["imported"]
                    check(self.plan["mode"]=="repair" and trial["split"]=="calibration" and
                          set(origin)=={"freeze","source","receipt"} and
                          all(len(origin[k])==64 for k in ("freeze","receipt")) and
                          Path(origin["source"]).name==origin["source"],"Invalid calibration-only reuse")
                    expected["imported"]=origin
                check(rec==expected,"Receipt ownership")
                required=({"construction.usdc","asset-cooked.json","measurement.json","environment.json","active.json","construction.json",
                           "substeps.npz","states.npz","robot.npz"} if op=="solve" else
                          {"probe.json","drop.npz","slide.npz","x1.npz",*(f"x{f}.npz" for f in self.plan["factors"])})
                check(required<=set(rec["response"]["traces"]),"Missing required physical witness")
                verify_files(dest,rec["response"])
            check(load(out/"environment.json")==env and load(out/"construction.json")==rcp,"Solver settings changed")

    def inspect(self,trial,ready):
        ep,c,name=trial["episode"],trial["config"],trial["run"]
        task=self.task
        run=self.root/"runs"/name
        dest=self.root/"reviews"/trial["id"]
        probes=self.root/"diagnostics"/name
        visual=load(self.root/"tracks"/f"{ep}.json")
        entry=self.plan["evidence"][str(ep)]
        case=entry["case"]
        env,recipe=c["environment"],c["recipe"]
        check(sha(self.root/"tracks"/f"{ep}.json")==entry["visual_sha256"],"Changed source video measurements")
        data=load(run/"measurement.json")
        proof=data["strict"]
        check(proof["state_sha256"]==entry["state_hash"] and proof["frames"]==entry["frames"] and
              data["command_sha256"]==entry["command_hash"] and proof["verified"],"Input trajectory changed")
        check(data["registration"]["environment_sha256"]==digest(env) and data["spec"]["case"]==f"{task:02d}-{ep}",
              "Inconsistent environment or recording")
        probe=load(probes/"probe.json")
        check(probe["construction"]==sha(run/"construction.usdc"),"Independent diagnostic scene changed")
        if name==trial["id"]:
            compare_reextraction(load(run/"active.json"),construction.readback(task,ep,run,recipe))
            if self.deep or "imported" in load(self.root/"receipts"/(name+"-solve.json")):
                compare_reextraction(data,construction.measure(task,adapter(task),ep,run,env,recipe))
                compare_reextraction(probe,solver.audit_probes(task,adapter(task),ep,run,probes,self.plan["factors"]))
        check("physical_reference" not in data["spec"],"Unregistered label")
        if trial["split"] in ("test","replay") and self.plan["physical_reference"]:
            data["spec"]["physical_reference"]=self.plan["physical_reference"]
        score=metric.evaluate(data,case)
        score["physical_readback"]=data["data"]["physical"]
        score["diagnostics"]=data["diagnostics"]
        check(score["strict_verified"],"Failed measured FK proof")
        with quality.LOCAL:
            original,review,registry=inspect(task,ep,c,run,case,visual,ready)
        verdict=combine(score,review,registry,probe,c)
        for fn,value in (("raw-review",original),("quality",review),("graph",registry),
                         ("probe",probe),("verdict",verdict),("crf",score)):
            self.record(dest/(fn+".json"),value)
        row=dict(trial,verdict=verdict,command_sha256=data["command_sha256"],
                 proofs={p.name:sha(p) for p in sorted(dest.glob("*.json")) if p.name!="diagnosis.json"},
                 simulation={k:sha(self.root/"receipts"/(name+"-"+k+".json")) for k in ("solve","probe")})
        self.rows.append(row)
        self.results[row["id"]]=dict(row=row,graph=registry,review=review,probe=probe)
        if self.live:
            print("REVIEW",trial["id"],verdict["status"],round(verdict["score"],4),review["summary"]["sections"],
                  "solver",probe["status"],flush=True)
        return row["id"]

    def batch(self,requests):
        if not requests:return []
        todo=[self.plan_trial(*r) for r in requests]
        services=self.services or [None]
        def lane(i):
            for trial,_ in todo[i::len(services)]:
                if trial["id"]==trial["run"]:self.simulate(trial,services[i])
        with ThreadPoolExecutor(max_workers=len(services)) as pool:
            list(pool.map(lane,range(len(services))))
        return [self.inspect(*item) for item in todo]
