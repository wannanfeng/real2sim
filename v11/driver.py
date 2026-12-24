"""Python owns study registration, solver scheduling and independent verification."""
import importlib
import os
from pathlib import Path
import sys
import time
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from experiments.io import ROOT,load,write,digest,plain,sha,parse
from . import agent,priors,evidence,metric,strict,materials,environment,registration
from .worker import adapter,atomic
from .metric import check
from .evidence import TASKS

VERSION="EvidenceReplay-11"
BASE=Path(__file__).parent
ROUNDS=(2,1)

def receipt(path,data,live):
    if live and not path.is_file():
        write(path,data)
    check(load(path)==data,"Changed record "+str(path))


def schedule(task,shots,only=None,focus=None):
    if focus is not None:
        check(focus in TASKS[task] and shots==[1] and not only, "Single calibration requires exactly one registered episode")
        return dict(task=task,shots=[1],calibration=[focus],roles={"expert-1":[focus]},tests=[],panels={"1":[]},focus=focus)
    if only is not None:
        check(not shots and type(only) is list and only and len(set(only))==len(only)
              and all(type(e) is int and e in TASKS[task] for e in only),"Unsupported recorded episode")
        return dict(task=task,shots=[],calibration=[],roles={},tests=[],panels={},fixed_episodes=only)
    check(shots and shots==sorted(set(shots)) and all(type(i)==int and i in (1,2,3) for i in shots),
          "Use distinct ordered shot counts")
    if task!=17:
        check(shots==[1],"This adapter has a single calibration recording")
    episodes=TASKS[task]
    training=episodes[:max(shots)]
    roles={f"expert-{i+1}":[ep] for i,ep in enumerate(training)}
    roles.update({f"master-{k}":training[:k] for k in shots if k>1})
    return dict(task=task,shots=shots,calibration=training,roles=roles,tests=episodes[len(training):],
                panels={str(k):episodes[k:] for k in shots})


def public(c):
    return dict({k:v for k,v in c.items() if k not in ("files","obs")},obs_sha256=sha(Path(c["obs"])))


def configuration(root,task,shots,known=None,collect=False,only=None,labels=None,reset=None,focus=None):
    from multidemo.contract import inventory
    plan=schedule(task,shots,only,focus)
    cases={ep:adapter(task).case(ep) for ep in ([focus] if focus else only or TASKS[task])}
    for ep,c in cases.items():
        c['reset_layout']=environment.baseline(task,ep)
        if ep in plan["calibration"]:
            c["geometry_evidence"]=registration.geometry(task,ep,c,adapter(task))
    if collect:evidence.prepare(root,task,list(cases))
    primary=next(iter(cases.values()))
    prior=priors.catalogue(primary,known)
    check(all(c["parameters"]==primary["parameters"] for c in cases.values()),"Inconsistent parameter scope")
    if reset is not None:
        check(only and len(only)==1,"A reset belongs to one specific fixed replay")
        environment.validate(task,only[0],reset)
        priors.validate(prior,reset["model"])
        for k,x in reset["model"].items():prior["parameters"][k]["default"]=x
    files={p.resolve() for p in BASE.glob("*.py") if not p.name.startswith("fit_")}
    if not only:
        files.add(BASE/("fit_"+environment.NAMES[task]+".py"))
    files.update((ROOT/"experiments").glob("*.py"))
    files.update([ROOT/"v9/metric.py", ROOT/"v9/__init__.py",ROOT/"experiments/physics_priors.json"])
    for c in cases.values():
        files.update(Path(f).resolve() for f in c["files"])
    # Track project-relative names only. The auxiliary mug project has its own root.
    def label(p):
        return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else "mug-project/"+str(p.relative_to(adapter(5).HOME))
    pins=inventory()
    for f in sorted(files):
        pins[label(f)]=sha(f)
    sources={}
    for ep,c in cases.items():
        path=root/"evidence"/f"{ep}.json"
        raw=load(path)
        coverage=evidence.verify(c,raw)
        check(coverage==load(root/"coverage"/path.name),"Changed coverage")
        check(c["stream"]=="strict-state","Wrong registered stream")
        q=strict.source(c["obs"])
        sources[str(ep)]=dict(state_hash=strict.signature(q),command_hash=strict.signature(q[1:]),frames=len(q),sha256=sha(path),coverage=digest(coverage),case=public(c),challenge=metric.priority(c))
    return dict(**plan,version=VERSION,code=pins,priors=(prior if only else registration.extend(prior,primary["windows"])),
                physical_prior=prior,reset=reset,pose_limits=list(environment.LIMITS[task]),evidence=sources,
                metric=metric.RULES,turns=([] if only else list(ROUNDS)),known=known or {},
                motion=strict.RULES,physical_reference=materials.references(labels,prior),
                selection="Pass count, lower press overtravel beyond 5.5 mm, mean CRF-v3.1, minimum CRF-v3.1, earlier candidate. Invalid candidates cannot win.",
                policy="Only authorized calibration evidence per role. No edits to motions or scoring. No test-driven changes.")


class Isaac:
    def __init__(self,task,box,gpu,timeout):
        self.task,self.box,self.gpu,self.timeout=task,box,gpu,timeout
        self.proc=None

    def wait(self,file):
        end=time.monotonic()+self.timeout
        while not file.is_file():
            if time.monotonic()>end or self.proc and self.proc.poll() is not None:
                raise RuntimeError("No Isaac response for "+file.name+" in "+str(self.box))
            time.sleep(.4)

    def __enter__(self):
        if not (self.box/"ready.json").is_file():
            self.box.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            env.pop("PYTHONPATH",None)
            env.pop("PRESS_DIR",None)
            binary=env.get("ISAAC_PYTHON")
            args=["-u","-m","v11.worker",str(self.box),str(self.task),str(self.gpu),str(self.timeout)]
            activate=ROOT.parent/"RoboLab/activate_robolab.sh"
            if not binary and activate.is_file():
                cmd=["bash","-c",'set -e; source "$1"; cd "$2"; shift 2; exec python "$@"',
                     "isaac",str(activate),str(ROOT)]+args
            else:
                cmd=[binary or sys.executable]+args
            with (self.box/"kit.log").open("xb") as out:
                self.proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            self.wait(self.box/"ready.json")
        info=load(self.box/"ready.json")
        check(info["task"]==self.task and info["worker"]==sha(BASE/"worker.py") and
            not (self.box/"stop").exists() and Path("/proc",str(info["pid"])).exists(),"Wrong or inactive simulator")
        self.index=len(list(self.box.glob("query-*.json")))
        check(len(list(self.box.glob("reply-*.json")))==self.index,"Worker already has pending jobs")
        return self

    def execute(self,ep,out,m,export=False,environment=None):
        i=self.index
        self.index+=1
        a=self.box/f"query-{i}.json"
        b=self.box/f"reply-{i}.json"
        atomic(a,dict(task=self.task,episode=ep,out=str(out),model=m,export=export,environment=environment,
                      adapter=sha(Path(adapter(self.task).__file__)),lock=sha(BASE/"strict.py")))
        self.wait(b)
        rec=load(b)
        check(rec["request"]==sha(a),"Wrong job receipt")
        return rec

    def __exit__(self,*exc):
        if self.proc:
            (self.box/"stop").touch()
            try:
                self.proc.wait(timeout=70)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=30)


def trial_brief(row):
    v=row["verdict"]
    if v.get("error"):return dict(id=row["id"],failed=["solver_error"])
    return dict(id=row["id"],episode=row["episode"],model=row["model"],score=round(v["score"],3),
                failed=v["failed"]+v["invalid"]+v["missing"],status=v["status"],
                tested_reset=row["environment"]["layout"],score_limits=v["caps"],parts=v["parts"],source_issues=v["source_issues"],
                diagnostics=v["diagnostics"],
                probes={p["id"]:p["value"] for s in v["stages"].values() for p in s["probes"]},
                stages={n:[round(s["contact"],3),round(s["response"],3)] for n,s in v["stages"].items()})


def unique(seq):
    seen=set()
    for m in seq:
        h=agent.model_key(m)
        if h not in seen:yield m
        seen.add(h)


class Run:
    def __init__(self,root,plan,services=None,archive=False,deep=False,model=None,seconds=300):
        self.root,self.p,self.sims=root,plan,services
        self.live=bool(services)
        self.archive=archive
        self.deep=deep
        self.model,self.seconds=model,seconds
        self.task=plan['task']
        self.prior=plan['priors']
        self.cases={int(e):q['case'] for e,q in plan['evidence'].items()}
        self.threads={}
        self.calls=[]
        self.cache={}
        self.commands={}
        self.references={}
        self.roles={}
        self.sessions={}
        self.trials=[]
        self.report={}
        self.inbox={}
        self.lock=None

    def note(self,event,**kw):
        if not self.live:return
        import json
        with (self.root/"events.jsonl").open("a") as log:
            log.write(json.dumps(dict(time=time.time(),event=event,**kw))+"\n")
        print(event,kw,flush=True)

    def record(self,path,data):
        receipt(self.root/path,plain(data),self.live)

    def check_inputs(self):
        check(sha(self.root/"protocol.json")==load(self.root/"registration.json")["protocol"],"Registration changed")
        check(self.p==load(self.root/"protocol.json") and self.p["metric"]==metric.RULES and self.p["version"]==VERSION,
              "Study definition changed")
        only=self.p.get("fixed_episodes")
        focus=self.p.get("focus")
        expect=schedule(self.task,self.p["shots"],only,focus)
        check(self.p["pose_limits"]==list(environment.LIMITS[self.task]),"Registered bounds changed")
        check(self.p["motion"]==strict.RULES and set(self.cases)==set([focus] if focus else only or TASKS[self.task]),"Motion or scope changed")
        materials.references(self.p["physical_reference"],self.p["physical_prior"])
        check(all(self.p[k]==v for k,v in expect.items()),"Changed panels")
        check(self.p["turns"]==([] if only else list(ROUNDS)) and self.prior==load(self.root/"priors.json"),"Budget or prior changed")
        for ep,c in self.cases.items():
            rec=self.p['evidence'][str(ep)]
            check(evidence.verify(c,load(self.root/"evidence"/f"{ep}.json"))==load(self.root/"coverage"/f"{ep}.json"),"Evidence ledger changed")
            check(sha(self.root/"evidence"/f"{ep}.json")==rec['sha256'] and
                  digest(load(self.root/"coverage"/f"{ep}.json"))==rec['coverage'] and
                  rec["challenge"]==metric.priority(c),"Evidence or difficulty changed")
        if not self.archive:
            check(self.p==configuration(self.root,self.task,self.p["shots"],self.p['known'],only=only,labels=self.p['physical_reference'],reset=self.p['reset'],focus=focus),"Code or assets changed")

    def solve(self,j,service):
        name,ep,m,split,who=j
        test=split in ("test","control","replay")
        check(bool(self.lock)==test,"Out-of-order solve")
        prior=priors.validate(self.prior,m)
        base=self.cases[ep]["reset_layout"]
        reset=self.p.get("reset")
        if reset is None:
            if "registration" in self.prior:
                reset=registration.decode(self.prior,base,m,
                       "Bounded, constant calibration from the authorized measured FK windows and camera observations. See the agent parameter receipts.")
            else:
                reset=dict(model=m,layout=base,table_mm=0.,evidence="Nominal registered F0 layout without pose corrections.")
        environment.validate(self.task,ep,reset,base)
        phys=reset["model"]
        priors.validate(self.p["physical_prior"],phys)
        out=self.root/"runs"/name
        file=out/"receipt.json"
        if self.live and not file.exists():
            check(not out.exists(),"Refuse to overwrite a trial")
            rec=service.execute(ep,out,phys,environment=reset)
            write(file,dict(id=name,episode=ep,settings=digest(m),solver=rec))
        receipt0=load(file)
        rec=receipt0["solver"]
        check(receipt0==dict(id=name,episode=ep,settings=digest(m),solver=rec),"Job mismatch")
        if rec.get("error"):
            result=dict(status="invalid",score=0.,accepted=False,failed=["solver_error"],error=rec["error"])
            cmd=None
        else:
            check(rec["measurement"]==sha(out/"measurement.json") and rec["model"]==digest(phys),"Measurement mismatch")
            check({"robot.npz","substeps.npz","states.npz","construction.usdc","environment.json"}<=set(rec["traces"]),"Missing physical proof")
            if not self.archive:
                for path,h in rec["traces"].items():
                    check(Path(path).name==path and sha(out/path)==h,"Changed trace "+path)
            d=load(out/"measurement.json")
            check(d["registration"]["environment_sha256"]==digest(reset),"Reset readback mismatch")
            if not self.archive:
                check(load(out/"environment.json")==reset,"Changed reset manifest")
            if self.deep:
                from . import strict
                alt=plain(strict.measure(self.task,adapter(self.task),ep,out,phys))
                compare_reextraction(d,alt)
            pin=self.p["evidence"][str(ep)]
            proof=d["strict"]
            check(proof["state_sha256"]==pin["state_hash"] and proof["frames"]==pin["frames"]
                  and d["command_sha256"]==pin["command_hash"],"Motion is not the original recorded state")
            check("physical_reference" not in d["spec"], "Only registered evaluator references may be used")
            if test and self.p["physical_reference"]:
                d["spec"]["physical_reference"]=self.p["physical_reference"]
            result=metric.evaluate(d,self.cases[ep])
            result["physical_readback"]=d["data"]["physical"]
            cmd=d["command_sha256"]
            check(d["spec"]["case"]==f"{self.task:02d}-{ep}","Wrong measured episode")
            result["diagnostics"]=d["diagnostics"]
            self.record(out/"verdict.json",result)
        if self.live:print("TRIAL",name,round(result["score"],3),result["status"],flush=True)
        return dict(id=name,episode=ep,model=m,split=split,owner=who,verdict=result,command_sha256=cmd,
                    prior_checks=prior,environment=reset,receipt=sha(file))

    def batch(self,jobs):
        if not jobs:return []
        self.note("physical_trials",ids=[j[0] for j in jobs])
        sims=self.sims or [None]
        def lane(i):return [(j,self.solve(j,sims[i])) for j in jobs[i::len(sims)]]
        with ThreadPoolExecutor(max_workers=len(sims)) as pool:
            results={job[0]:r for batch in pool.map(lane,range(len(sims))) for job,r in batch}
        rows=[]
        for name,ep,m,split,owner in jobs:
            r=results[name]
            if not r["verdict"].get("error"):
                cmd=r["command_sha256"]
                ref=r["verdict"]["signature"]
                check(len(cmd)==64 and self.commands.setdefault(ep,cmd)==cmd,"Robot input changed")
                check(self.references.setdefault(ep,ref)==ref,"Reference rules changed")
            self.trials.append(r)
            rows.append(r)
        return rows

    def fit_jobs(self,requests):
        todo={}
        for label,eps,m,group,who in requests:
            for e in eps:
                key=(e,agent.model_key(m))
                if key not in self.cache and key not in todo:
                    todo[key]=(label+f"-ep{e}",e,m,group,who)
        for key,r in zip(todo,self.batch(list(todo.values())),strict=True):
            self.cache[key]=r

    def get(self,ep,m):
        return self.cache[ep,agent.model_key(m)]

    def select(self,eps,pool):
        def rank(m):return metric.rank([self.get(ep,m)["verdict"] for ep in eps])
        def preference(m):
            r=rank(m)
            if r is None:return None
            overtravel=0.
            if self.task==17:
                for e in eps:
                    info=self.get(e,m)["verdict"]["diagnostics"]["presses"]
                    overtravel=max(overtravel,max(x["max_stroke_mm"] for x in info.values())-5.5)
            return (r[0],-overtravel,r[1],r[2])
        ok=[(preference(m),-i) for i,m in enumerate(pool) if rank(m) is not None]
        check(ok,"No structurally valid candidate")
        _,n=max(ok)
        result=rank(pool[-n])
        return dict(index=-n,model=pool[-n],passes=result[0],mean=result[1],minimum=result[2],
                    qualified=result[0]==len(eps),trials=[self.get(e,pool[-n])["id"] for e in eps])

    def question(self,name,turn,pool,history):
        eps=self.p["roles"][name]
        real={}
        references={}
        for ep in eps:
            case=self.cases[ep]
            if ep not in self.inbox:
                local=case
                self.inbox[ep]=evidence.packet(local,load(self.root/"evidence"/f"{ep}.json"))
            real.update(self.inbox[ep])
            d=load(self.root/"runs"/self.get(ep,priors.default(self.prior))["id"]/"measurement.json")
            references[str(ep)]=[dict(id=x["id"],stage=x["stage"],target=x["target"],tol=x["tol"],
                kind=x["kind"],unit=x["unit"],origin=x["origin"],required=x["required"]) for x in d["probes"]]
        master=name.startswith("master-")
        return dict(task=self.task,role="master" if master else "expert",episodes=eps,round=turn,count=ROUNDS[turn-1],
                geometry={str(ep):registration.hints(self.cases[ep]) for ep in eps},
                priors=self.prior,seen=pool,real=real,allowed=evidence.admissible(self.prior["parameters"],real),
                notes=evidence.sensors.NOTES,reference=references,metrics=metric.RULES,
                stage_fields=["contact_credit","response_credit"],
                trials=[trial_brief(self.get(ep,m)) for m in pool for ep in eps],
                best=self.select(eps,pool),previous=history,streams=[self.cases[ep]["stream"] for ep in eps],
                experts=[self.roles[f"expert-{i+1}"] for i in range(len(eps))] if master else [])

    def ask(self,name,q):
        folder=self.root/"agents"/name
        dst=folder/f"r{q['round']}"
        self.record(dst/"input.json",q)
        if self.live and not (dst/"accepted.json").is_file():
            if name not in self.sessions:
                self.sessions[name]=self.stack.enter_context(agent.Session(folder,self.model,self.seconds))
            session=self.sessions[name]
            for attempt in range(3):
                request=dict(q)
                if attempt:request.update(correction=feedback)
                answer,meta=session.ask(request)
                try:
                    agent.vet(q,answer)
                except (ValueError,KeyError,TypeError) as exc:
                    feedback=str(exc)[:240]
                    write(dst/f"rejected-{attempt}.json",dict(answer=answer,meta=meta,reason=feedback))
                    if attempt==2:raise
                    continue
                write(dst/"answer.json",answer)
                write(dst/"accepted.json",dict(meta=meta,request=digest(agent.prompt(request)),response=digest(answer),
                                              correction=request.get("correction"),attempt=attempt))
                break
        answer=load(dst/"answer.json")
        ok=load(dst/"accepted.json")
        req=dict(q)
        if ok["correction"]:req["correction"]=ok["correction"]
        check(ok["request"]==digest(agent.prompt(req)) and ok["response"]==digest(answer),"Unsealed model proposal")
        m=ok["meta"]
        who=load(folder/"session.json")
        check(all(who[k]==m[k] for k in who) and not m["tools"] and m["usage"] and m["sandbox"]=="readOnly",
              "Inconsistent modeler provenance")
        check(m["resumed"]==(q["round"]>1 or ok["attempt"]>0),"Not a fresh or exact resumed session")
        links=agent.vet(q,answer)
        self.record(dst/"coverage.json",links)
        return answer,dict(**ok,agent=name,round=q["round"],cited=links["used"],deferred=links["deferred"])

    def iterate(self,names,pools,kind):
        if not names:return
        histories={n:[] for n in names}
        for turn in (1,2):
            queries={n:self.question(n,turn,pools[n],histories[n]) for n in names}
            self.note("agent_round",role=kind,round=turn,scope={n:q["episodes"] for n,q in queries.items()})
            jobs=[]
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                for n,(answer,call) in zip(names,pool.map(lambda a:self.ask(a,queries[a]),names),strict=True):
                    tid=call["meta"]["thread_digest"]
                    check(self.threads.setdefault(n,tid)==tid and len(set(self.threads.values()))==len(self.threads),
                          "Role or thread collision")
                    histories[n].append(answer)
                    self.calls.append(call)
                    for i,m in enumerate(answer["models"],1):
                        pools[n].append(m)
                        jobs.append((f"{n}-r{turn}-m{i}",queries[n]["episodes"],m,kind,n))
            self.fit_jobs(jobs)
        for n in names:
            eps=self.p["roles"][n]
            choice=self.select(eps,pools[n])
            info=dict(episodes=eps,rounds=histories[n],selection=choice,
                      trials=[trial_brief(self.get(e,m)) for m in pools[n] for e in eps])
            self.record(f"agents/{n}/experience.json",info)
            self.roles[n]=info
            self.note("selected",agent=n,passed=choice["passes"],index=choice["index"])

    def replay(self):
        # Exactly one frozen, pre-registered model. No training or success-conditioned retry.
        p=self.p
        model=priors.default(self.prior)
        jobs=[(f"strict-ep{ep}",ep,model,"replay","registered") for ep in p["fixed_episodes"]]
        self.record("freeze.json",dict(protocol=sha(self.root/"protocol.json"),model=model,episodes=p["fixed_episodes"]))
        self.lock=sha(self.root/"freeze.json")
        self.note("frozen",receipt=self.lock)
        self.record("testing-started.json",dict(freeze=self.lock,jobs=jobs))
        self.batch(jobs)
        self.check_inputs()
        summary=dict(task=self.task,version=VERSION,shots=[],roles={},calibration=[],tests=[],panels={},
                     fixed_episodes=p["fixed_episodes"],models={"registered":model},selected={},rows=self.trials,
                     calls=[],freeze=self.lock)
        self.record("summary.json",summary)
        self.note("completed",n=len(self.trials))
        if not self.live:
            log=[parse(line) for line in (self.root/"events.jsonl").read_text().splitlines()]
            check([x["event"] for x in log]==["frozen","physical_trials","completed"] and
                  log[0]["receipt"]==self.lock and log[1]["ids"]==[j[0] for j in jobs],"Unexpected replay sequence")
        return summary

    def run(self):
        self.check_inputs()
        p=self.p
        if self.live:
            check(not (self.root/"testing-started.json").exists(),"A sealed test cannot be retried")
        if p.get("fixed_episodes"):
            return self.replay()
        with ExitStack() as self.stack:
            training=p["calibration"]
            default=priors.default(self.prior)
            self.fit_jobs([("nominal",training,default,"nominal","original")])
            check(all(self.get(e,default)["verdict"]["status"]!="invalid" for e in training),"Invalid nominal trial")
            experts=[k for k in p["roles"] if k.startswith("expert")]
            masters=[k for k in p["roles"] if k.startswith("master")]
            from .seeding import bootstrap
            boot=bootstrap(self,experts,{k:[default] for k in experts})
            self.iterate(experts,boot,"expert")
            pools={}
            jobs=[]
            for n in masters:
                eps=p["roles"][n]
                pool=list(unique([default]+[self.roles[e]["selection"]["model"] for e in experts[:len(eps)]]))
                pools[n]=pool
                for i,m in enumerate(pool[1:],1):jobs.append((f"transfer-{n}-m{i}",eps,m,"cross",n))
            self.fit_jobs(jobs)
            self.iterate(masters,pools,"master")
        self.check_inputs()
        check(set(self.threads)==set(p["roles"])=={x.name for x in (self.root/"agents").iterdir() if x.is_dir()},
              "Unexpected modeling role")
        chosen={str(k):self.roles["expert-1" if k==1 else f"master-{k}"]["selection"] for k in p["shots"]}
        self.record("freeze.json",dict(protocol=sha(self.root/"protocol.json"),calls=self.calls,
                    calibration=digest(self.trials),threads=self.threads,chosen=chosen,experiences=digest(self.roles)))
        self.lock=sha(self.root/"freeze.json")
        self.note("frozen",receipt=self.lock)
        jobs=[(f"test-k{k}-ep{ep}",ep,chosen[str(k)]["model"],"test",f"k{k}")
              for k in reversed(p["shots"]) for ep in p["panels"][str(k)]]
        if self.task==5 and not p.get("focus"):
            # Fresh independent reset with the frozen model, then a predeclared low-friction sensitivity check.
            winner=chosen["1"]["model"]
            perturbed=dict(winner)
            if not self.prior['parameters']['rack_mu']['locked']:
                perturbed['rack_mu']=.2 if winner['rack_mu']>.4 else .95
            jobs=[("repeat-k1-ep99",99,winner,"control","repeat")]
            if perturbed!=winner:jobs.append(("friction-k1-ep99",99,perturbed,"control","friction"))
        self.record("testing-started.json",dict(freeze=self.lock,jobs=jobs))
        self.batch(jobs)
        check(self.lock==sha(self.root/"freeze.json"),"Frozen model changed")
        self.check_inputs()
        summary=dict(task=self.task,version=VERSION,shots=p["shots"],roles=p["roles"],calibration=training,
              tests=p["tests"],panels=p["panels"],models={k:v["model"] for k,v in chosen.items()},
              selected=chosen,rows=self.trials,calls=self.calls,freeze=self.lock)
        self.record("summary.json",summary)
        self.note("completed",n=len(self.trials))
        if not self.live:
            entries=[parse(t) for t in (self.root/"events.jsonl").read_text().splitlines()]
            frozen=[i for i,v in enumerate(entries) if v["event"]=="frozen"]
            check(len(frozen)==1 and entries[frozen[0]]["receipt"]==self.lock,"Freeze log mismatch")
            check(not any(x["event"]=="agent_round" for x in entries[frozen[0]:]),"Post-test feedback")
            check([e["ids"] for e in entries[frozen[0]:] if e["event"]=="physical_trials"]==([[j[0] for j in jobs]] if jobs else []),
                  "Unregistered tests")
        return summary


def compare_reextraction(left,right,path="root"):
    # USD and SciPy builds can differ by a few machine ulps.
    import math
    if type(left) in (float,int) and type(right) in (float,int):
        check(math.isclose(left,right,abs_tol=1e-7,rel_tol=1e-7),"Numerical recheck failed "+path)
    elif type(left)==dict and type(right)==dict:
        check(left.keys()==right.keys(),"Changed measurement fields "+path)
        for k in left:compare_reextraction(left[k],right[k],path+"."+k)
    elif type(left)==list and type(right)==list:
        check(len(left)==len(right),"Changed length "+path)
        for i,(a,b) in enumerate(zip(left,right)):compare_reextraction(a,b,path+"."+str(i))
    else:check(type(left)==type(right) and left==right,"Changed measurement "+path)
