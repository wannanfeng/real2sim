"""Fresh, tool-free Codex hypotheses over an enumerated, evidence-scoped operator set."""
from pathlib import Path
from unittest.mock import patch
from experiments.io import load,write,digest,plain
from v11 import agent
from v11.metric import check
from v12.quality import feedback

SYSTEM="""You are an object-centric Real2Sim repair specialist.
Pick exactly one authorized experiment for the first physically identifiable issue.
The measured 14-channel motion and all real anchors are immutable. Do not invent missing observations.
Calibrate from independent camera evidence. Keep the same object model for every interaction including
failed attempts. Never use friction to explain a missing pinch or alter physics to conceal a camera error.
Select a constructor only when supported by source surfaces, a dynamics change only after contact,
and an integration refinement only as a numerical check. Conserve all earlier passing observations.
For master roles use all supplied calibration episodes, with one shared world hypothesis.
Your choice is applied by Python in an isolated PhysX process. No tools or paths. English JSON only.
Cite a specific object and evidence, a falsifiable prediction, and a reason to roll back. No code."""


def prompt(q):
    import json
    return SYSTEM+"\n"+json.dumps(q,separators=(",",":"),allow_nan=False)


def schema(q):
    fields=dict(choice={"type":"string","enum":[x["id"] for x in q["choices"]]},
                evidence={"type":"string"},prediction={"type":"string"},rollback={"type":"string"})
    return dict(type="object",properties=fields,required=list(fields),additionalProperties=False)


def packet(role,turn,active,options,decisions):
    visible=[]
    for result in active:
        g=result["graph"]
        visible.append(dict(episode=g["episode"],review=feedback(result["review"]),
                     first_failure=g["first_failure"],events=[
                     dict(stage=r["stage"],object=r["object"],status=r["status"],reason=r["reason"][:220])
                     for r in g["events"]],unit_tests=result["probe"]["fixtures"],
                     integrity=result["probe"]["status"]))
    choices=[]
    for i,o in enumerate(options):
        choices.append(dict(id=str(i),episode=o["episode"],affected=o["affected"],operator=o["operator"],object=o["object"],stage=o["stage"],
                            evidence=o["evidence"],hypothesis=o["reason"]))
    return plain(dict(role=role,round=turn,calibration=visible,choices=choices,
                      history=[{k:d[k] for k in ("operator","reason","promoted","before","after")} for d in decisions]))


def validate(q,a):
    spec=schema(q)
    check(type(a) is dict and set(a)==set(spec["required"]) and all(
        type(a[k]) is str and 8<=len(a[k].strip())<=3000 for k in ("evidence","prediction","rollback")) and
        a["choice"] in spec["properties"]["choice"]["enum"],"Unregistered or incomplete operator")
    return int(a["choice"])


class Adviser:
    def __init__(self,lab,stack,model,timeout):
        self.lab=lab
        self.stack=stack
        self.model=model
        self.timeout=timeout
        self.sessions={}
        self.turns={}
        self.owners={}
        self.calls=[]

    def choose(self,owner,active,options,decisions):
        lab=self.lab
        if lab.plan["backend"]=="python":return 0
        check(not lab.lock and all(r["row"]["split"]!="test" and r["row"]["episode"] in lab.plan["roles"][owner]
                                  for r in active),"Unauthorized model feedback")
        self.turns[owner]=turn=self.turns.get(owner,0)+1
        q=packet(owner,turn,active,options,decisions)
        folder=lab.root/"agents"/owner
        dst=folder/f"r{turn}"
        lab.record(dst/"input.json",q)
        if lab.live and not (dst/"choice.json").exists():
            if owner not in self.sessions:
                self.sessions[owner]=self.stack.enter_context(agent.Session(folder,self.model,self.timeout))
            with patch.object(agent,"schema",schema),patch.object(agent,"prompt",prompt):
                ans,meta=self.sessions[owner].ask(q)
            validate(q,ans)
            write(dst/"choice.json",dict(answer=ans,meta=meta,input_sha256=digest(prompt(q)),output_sha256=digest(ans)))
        item=load(dst/"choice.json")
        meta=item["meta"]
        check(item["input_sha256"]==digest(prompt(q)) and item["output_sha256"]==digest(item["answer"])
              and not meta["tools"] and meta["usage"] and meta["sandbox"]=="readOnly"
              and meta["resumed"]==(turn>1),"Model choice receipt changed")
        tid=meta["thread_digest"]
        check(self.owners.setdefault(tid,owner)==owner,"Cross-role model history")
        check(load(folder/"session.json")["thread_digest"]==tid,"Agent changed threads")
        self.calls.append(dict(owner=owner,turn=turn,receipt=digest(item),thread=tid))
        return validate(q,item["answer"])
