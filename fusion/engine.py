"""Run or independently reconstruct the same experiment graph using sealed records."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from experiments.io import ROOT,digest,load,parse,sha,write
from experiments.metric import score
from multidemo.contract import SCRIPTS,inventory,validate_inputs,RULE
from multidemo.controller import inspect,note
from .agents import Session,prompt
from .feedback import feedback
from .protocol import VERSION,TURNS,CONTROLS,topology,experiment,require,normalize


def make_plan(root,shots,control,controls,lanes,model):
    p=validate_inputs(root)
    files=inventory()
    for file in sorted((ROOT/"fusion").glob("*.py")):
        files[str(file.relative_to(ROOT))]=sha(file)
    return dict(version=VERSION,task=17,shots=shots,graph=topology(shots,p["order"]),split=p,
                control=control,controls=[m for m in CONTROLS if m!=control] if controls else [],
                turns=list(TURNS),ranking=RULE,lanes=lanes,model=model,
                evidence=sha(root/"evidence.json"),allocation=sha(root/"allocation.json"),
                files=files,prompt_policy="Only own calibration episodes. One thread per role. Master receives local and cross-replay evidence.",
                test_policy="One evaluation per intended row. All requested folds sealed before testing. No test-driven edits.")


def register(root,plan):
    write(root/"protocol.json",plan)
    receipt=sha(root/"protocol.json")
    write(root/"registration.json",dict(protocol_sha256=receipt))
    note(root,"registered",receipt=receipt,shots=plan["shots"],control=plan["control"],graph=plan["graph"])


def verify(root,archive=False):
    p=load(root/"protocol.json")
    require(sha(root/"protocol.json")==load(root/"registration.json")["protocol_sha256"],"Registration changed")
    require(p["version"]==VERSION and p["turns"]==list(TURNS) and p["ranking"]==RULE and
            p["graph"]==topology(p["shots"],p["split"]["order"]),"Unsupported protocol")
    if archive:
        require(p["allocation"]==sha(root/"allocation.json") and p["evidence"]==sha(root/"evidence.json"),
                "Archived evidence changed")
    else:
        require(p==make_plan(root,p["shots"],p["control"],bool(p["controls"]),p["lanes"],p["model"]),
                "Protocol, asset, implementation or packet changed")
    return p


def compact_row(root,job,rec,row):
    """Check the portable measurements. The raw-trace audit additionally requires the full run."""
    require(job["id"]==rec["id"]==row["id"] and job["episode"]==row["episode"],"Trial identity mismatch")
    if rec.get("error"):
        require(row==inspect(root,rec,job),"Failure omitted")
        return
    ep=str(job["episode"])
    d=root/"runs"/job["id"]
    packet=root/"packets"/ep
    ref=load(packet/"reference.json")
    inputs=load(root/"evidence.json")["packets"][ep]
    require(sha(packet/"reference.json")==inputs["reference.json"] and
            sha(packet/"layout.json")==inputs["layout.json"],"Reference or layout changed")
    require(sha(d/"observation.json")==rec["observation_sha256"] and rec["model_sha256"]==digest(job["model"])
            and rec["episode"]==job["episode"],"Measurement or model changed")
    obs=load(d/"observation.json")
    actual=score(ref,obs)
    diag=actual["diagnostics"]
    cfg=load(d/"config.json")
    require(sha(d/"config.json")==diag["params_sha256"] and diag["obs_sha256"]==ref["obs_sha256"]==inputs["obs.npz"]
            and cfg["params"]==dict(load(SCRIPTS/"world.json"),**job["model"]) and
            cfg["layout"]==load(packet/"layout.json") and cfg["adapter"]==load(SCRIPTS/"demo.json")
            and cfg["mode"]==job["control"]==row["control"],"Command or model mismatch")
    require(all(row[k]==actual[k] for k in ("score","contact_f1","response","coverage","invalid")) and
            all(row[k]==diag[k] for k in ("tcp_rms_mm","tcp_peak_mm","command_sha256")) and
            row["base_drift_mm"]==obs["values"]["max_base_drift_mm"] and row["simulated"]==obs["values"]["sequence"] and
            row["issued"]==ref["instruction_sequence"] and row["observed"]==ref["goal"][0]["target"] and
            row["source_complete"]==ref["instruction_supported"] and row["physical_pass"]==actual["accepted"]
            and row["accepted"]==(actual["accepted"] and row["source_complete"] and row["issued"]==row["simulated"]),
            "Recomputed outcome mismatch")


class Engine:
    def __init__(self,root,plan,services=None,timeout=240,archive=False,expected=None):
        self.root=root
        self.spec=plan
        self.timeout=timeout
        self.services=services
        self.live=services is not None
        self.archive=archive
        self.expected=expected
        self.sessions={}
        self.threads={}
        self.turns=set()
        self.calls=[]
        self.trials=[]
        self.cmd={}
        self.ids=set()
        self.stages=[]
        self.checks={}
        self.stack=ExitStack()
        self.frozen=None

    def record(self,path,value):
        f=self.root/path
        if self.live and not f.exists():
            write(f,value)
        require(load(f)==value,"Record mismatch "+str(path))
        return value

    def close_agents(self):
        self.stack.close()
        self.sessions.clear()

    def conversation(self,who,packet):
        dest=self.root/"agents"/who
        turn=packet["round"]
        r=dest/f"r{turn}"
        self.record(r/"input.json",packet)
        request=digest(prompt(packet))
        if not (r/"answer.json").is_file() and self.live:
            if who not in self.sessions:
                require(turn==1 or (dest/".local-thread").is_file(),"Cannot silently replace a live agent")
                self.sessions[who]=self.stack.enter_context(Session(dest,self.spec["model"],self.timeout))
            reply,receipt=self.sessions[who].ask(packet)
            normalize(reply,packet["count"],[x["model"] for x in packet["trials"]])
            write(r/"answer.json",reply)
            write(r/"receipt.json",dict(**receipt,request=request,response=digest(reply)))
        reply=load(r/"answer.json")
        receipt=load(r/"receipt.json")
        role=load(dest/"session.json")
        require(receipt["request"]==request and receipt["response"]==digest(reply) and not receipt["tools"]
                and role["transport"]=="codex-exec" and receipt["resumed"]==(turn>1)
                and role["sandbox"]=="readOnly" and
                all(receipt[k]==v for k,v in role.items()),"Invalid session provenance")
        return reply,receipt

    def ask(self,kind,turn,packets):
        if self.live:
            note(self.root,"agent_inputs",role=kind,turn=turn,episodes={n:p["episodes"] for n,p in packets.items()})
        def get(name):
            return self.conversation(name,packets[name])
        replies={}
        with ThreadPoolExecutor(max_workers=len(packets)) as pool:
            for name,(reply,receipt) in zip(packets,pool.map(get,packets),strict=True):
                session=receipt["thread_digest"]
                require(session==self.threads.setdefault(name,session) and
                        len(self.threads)==len(set(self.threads.values())) and receipt["turn_digest"] not in self.turns,
                        "A role changed thread, two roles share one thread, or a turn was reused")
                self.turns.add(receipt["turn_digest"])
                self.calls.append(dict(name=name,turn=turn,episodes=packets[name]["episodes"],**receipt))
                replies[name]=reply
        if self.live:
            note(self.root,"agent_proposals",role=kind,turn=turn,responses=digest(replies))
        return replies

    def lesson(self,who,obj):
        self.record(Path("agents")/who/"experience.json",obj)
        if self.live:
            note(self.root,"experience_saved",name=who,episodes=obj["episodes"],winner=obj["selected"])

    def chunk(self,label,index,jobs):
        stage=f"{label}-s{index}"
        path=self.root/"stages"/(stage+".json")
        if self.live and not path.exists():
            self.services[index].run(stage,jobs)
        rec=load(path)
        require(rec["jobs"]==jobs,"Changed jobs in "+stage)
        for job,record,row in zip(jobs,rec["records"],rec["rows"],strict=True):
            if self.archive:
                compact_row(self.root,job,record,row)
            else:
                require(inspect(self.root,record,job)==row,"Solver recheck failed")
        return stage,rec["rows"]

    def solve(self,label,jobs):
        n=min(self.spec["lanes"],len(jobs))
        require(n>0,"Empty solver batch")
        def run(i):
            return self.chunk(label,i,jobs[i::n])
        rows={}
        with ThreadPoolExecutor(max_workers=n) as pool:
            for stage,values in pool.map(run,range(n)):
                self.stages.append(stage)
                for row in values:
                    require(row["id"] not in self.ids,"Duplicate physical job")
                    self.ids.add(row["id"])
                    rows[row["id"]]=row
                    if not row["error"]:
                        key=(row["episode"],row["control"])
                        require(self.cmd.setdefault(key,row["command_sha256"])==row["command_sha256"],
                                "Changing physical parameters changed the robot input")
        ordered=[rows[j["id"]] for j in jobs]
        self.trials.extend(ordered)
        return ordered

    def measure(self,label,jobs):
        require(self.frozen is None,"Calibration is closed")
        rows=self.solve(label,jobs)
        records=[]
        for r in rows:
            name=Path("feedback")/(r["id"]+".json")
            data=load(self.root/name) if self.archive else feedback(self.root,r)
            self.record(name,data)
            self.checks[r["id"]]=digest(data)
            records.append(dict(row=r,feedback=data))
        return records

    def freeze(self,result):
        require(verify(self.root,self.archive)==self.spec,"Changed registration")
        g=self.spec["graph"]
        expected=set(g["experts"])|set(g["masters"])
        actual={d.name for d in (self.root/"agents").iterdir() if d.is_dir()}
        require(expected==set(self.threads)==actual and len(self.calls)==len(expected)*len(TURNS),
                "Unexpected number of agents or turns")
        receipt=dict(**result,protocol_sha256=sha(self.root/"protocol.json"),calls=self.calls,
                     measured=digest(self.trials),feedback=digest(self.checks))
        self.record("freeze.json",receipt)
        self.frozen=sha(self.root/"freeze.json")
        self.record("freeze-receipt.json",dict(sha256=self.frozen))
        if self.expected:
            require(self.frozen==self.expected,"Wrong external freeze receipt")
        if self.live:
            note(self.root,"all_models_frozen",receipt=self.frozen,owners=g["final"])

    def test(self,jobs):
        require(self.frozen and self.frozen==sha(self.root/"freeze.json"),"No valid freeze")
        if self.live and (self.root/"testing-started.json").exists():
            raise FileExistsError("This study has opened the test set. Run audit instead.")
        self.record("testing-started.json",dict(freeze=self.frozen,jobs=jobs))
        rows=self.solve("heldout",jobs)
        require(sha(self.root/"freeze.json")==self.frozen and self.spec==verify(self.root,self.archive),
                "Study changed during evaluation")
        require(set(self.stages)==set(p.stem for p in (self.root/"stages").glob("*.json")),"Unexpected stages")
        self.record("complete.json",dict(freeze=self.frozen,tests=digest(rows),total=len(self.trials),
                                      turns=len(self.calls),threads=len(self.threads),stages=self.stages))
        if self.live:
            note(self.root,"completed",trials=len(self.trials),tests=len(rows))
        else:
            events=[parse(line) for line in (self.root/"events.jsonl").read_text().splitlines()]
            opened=[i for i,x in enumerate(events) if x["stage"]=="stage_started" and x["label"].startswith("heldout-")]
            locks=[i for i,x in enumerate(events) if x["stage"]=="all_models_frozen" and x["receipt"]==self.frozen]
            require(len(locks)==1 and opened and min(opened)>locks[0],"Invalid freeze order")
            require(not any(x["stage"] in ("agent_inputs","agent_proposals","experience_saved") for x in events[locks[0]+1:]),
                    "Modeling feedback after freeze")
        return rows

    def run(self):
        try:
            return experiment(self,self.spec)
        finally:
            self.close_agents()
