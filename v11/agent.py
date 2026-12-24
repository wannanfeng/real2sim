"""Constrained fresh CLI modelers. An agent receives calibration-only evidence and no tools."""
import json
import os
import signal
import subprocess
import tempfile
import time
from experiments.io import digest,load,parse,write
from .evidence import CHANNELS,cite
from .metric import check
from .priors import validate

SYSTEM="""You are identifying a physical scene from recorded demonstrations. English JSON only.
Work only with the supplied measurements. No tools, shell, filesystem, external requests, searching or messaging.
Propose only the listed shared physical and static reset coefficients. Your first priority is to place
the scene relative to the recorded robot. For each object, compare its registered F0 position and orientation
to the measured TCP, finger sweep, RGB, wrist and depth constraints. Translate the calibrated worktop with all
assets together using table_mm. Apply per-object dx,dy,dyaw as residuals on F0, never as absolute coordinates.
Use a single constant reset transform per object, shared over every frame. Do not use per-event pose offsets.
Stay inside the registration radius and the observed uncertainty. Preserve fits that already work and predict
changes for missed contacts. A gap before touch requires geometric diagnosis first. A spring or friction change
can change response only after contact. Use one controlled geometry hypothesis, then a physics alternative if justified.
Scores are CRF-v3.1 on [0,1], with an acceptance threshold of 0.80 and hard gates. No motion edits, robot tuning, geometry changes,
per-episode branches, solver settings or switch threshold edits. Respect locks, units, bounds and positive preload.
Both arms and all gripper channels follow measured observation.state exactly. The leader action, effort
and other channels are diagnostic only. Pads are kinematic. Robot rate and compliance settings are bypassed.
If contact is missing, say which parameters are unidentifiable. Never claim that friction creates contact.
Study the per-stage sensor evidence and the measured simulation residuals together, including difficult cases.
A depth or RGB region does not identify an object by itself. The torque contrast is not a calibrated force.
Separate observed cues, uncertain proxies and engineering assumptions. Do not invent measurements.
For every parameter, link a related authorized window and an available channel. Give a testable prediction.
Review all eight channels, citing a real window used or 'defer' with a concrete explanation. A channel used
in any parameter must also be cited in channels. Review every eligible episode including failures.
Do not assert causality or a hardware coefficient from weak evidence. Use the source catalog to guide hypotheses.
Propose complete model dictionaries. Keep the original nominal and earlier alternatives out of the new list.
Favor small interpretable alternatives, a controlled sensitivity test and a falsifiable hypothesis.
On turn two incorporate measured failures and preserve prior successes. Do not optimize visual appearance.
One primary hypothesis per alternative. The Python verifier handles scoring, eligibility and fallback selection.
Keep all prose fields brief, specific and at least eight characters long.
"""


def schema(q):
    def rec(fields):return dict(type="object",properties=fields,required=list(fields),additionalProperties=False)
    def option(items):return dict(type="string",enum=list(items))
    text={"type":"string"}
    coeffs=q["priors"]["parameters"]
    model=rec({k:dict(type="number") for k in coeffs})
    details=rec({k:rec(dict(window=option(q["allowed"][k]),channel=option(CHANNELS),
                            prior=option(["P."+k]),prediction=text)) for k in coeffs})
    channels=rec({c:rec(dict(window=option(["defer"]+[i for i,w in q["real"].items() if c in w["observed"]]),
                              reason=text)) for c in CHANNELS})
    episodes=rec({str(ep):rec(dict(window=option([i for i in q["real"] if i.startswith(f"E{ep}.")]),
                                     finding=text)) for ep in q["episodes"]})
    return rec(dict(rationale=text,parameters=details,episodes=episodes,channels=channels,
                    models=dict(type="array",minItems=q["count"],maxItems=q["count"],items=model)))


def prompt(q):
    role=("Separate expert. Fit only your single recording." if q["role"]=="expert" else
          "Master. Reconcile conflicting local estimates by object using the independent histories and their cross-replays. Use one common world per alternative.")
    return SYSTEM+role+"\nReturn exactly "+str(q["count"])+" novel models.\n"+json.dumps(q,separators=(",",":"),allow_nan=False)


def model_key(model):
    return tuple((k,float(x)) for k,x in sorted(model.items()))


def vet(q,a):
    receipt=cite(a,q)
    check(type(a['models']) is list and len(a["models"])==q["count"],"Wrong proposal count")
    seen={model_key(c) for c in q["seen"]}
    receipt["prior_checks"]=[]
    for m in a["models"]:
        report=validate(q["priors"],m)
        key=model_key(m)
        check(key not in seen,"Repeated candidate. Change a physical coefficient.")
        seen.add(key)
        receipt["prior_checks"].append(report)
    return receipt
class Session:
    """A CLI session starts in a blank directory and continues by explicit ID only."""
    def __init__(self,dest,model,timeout):
        self.dest=dest
        self.model=model
        self.timeout=timeout
        self.identity=None
        self.tid=None

    def __enter__(self):
        self.dest.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(prefix="r2s-expert-")
        self.env={k:v for k,v in os.environ.items() if k in (
            "PATH","HOME","USER","LOGNAME","SHELL","LANG","CODEX_HOME","AI_PFS_ROOT","OPENAI_API_KEY",
            "OPENAI_BASE_URL","HTTPS_PROXY","HTTP_PROXY","NO_PROXY","SSL_CERT_FILE","NODE_EXTRA_CA_CERTS")}
        key=self.dest/".local-thread"
        if key.exists():
            self.tid=key.read_text().strip()
            self.identity=load(self.dest/"session.json")
            if digest(self.tid)!=self.identity["thread_digest"]:
                raise ValueError("Invalid local session key")
        return self

    def ask(self,packet):
        from pathlib import Path
        import uuid
        request=prompt(packet)
        folder=Path(self.tmp.name)
        dest=Path(tempfile.mkdtemp(prefix="attempt-",dir=self.dest/f"r{packet['round']}"))
        schema_path=folder/(dest.name+".json")
        output=folder/(dest.name+".txt")
        write(schema_path,schema(packet))
        resume=self.tid is not None
        if not resume and packet["round"]!=1:
            raise RuntimeError("Refuse to substitute a new session on a feedback turn")
        argv=["codex","exec","--sandbox","read-only"]
        if resume:
            argv.append("resume")
        argv+=["--skip-git-repo-check","--ignore-user-config","--json",
               "--output-schema",str(schema_path),"--output-last-message",str(output)]
        if self.model:
            argv+=["--model",self.model]
        if resume:
            argv.append(self.tid)
        argv+=["-"]
        tic=time.monotonic()
        with (dest/"events.jsonl").open("xb") as log,(dest/"stderr.log").open("xb") as err:
            proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=log,stderr=err,
                                  start_new_session=True,cwd=folder,env=self.env)
            try:
                proc.communicate(request.encode(),timeout=self.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        tids=[]
        usage=[]
        tools=[]
        for line in (dest/"events.jsonl").read_text(errors="replace").splitlines():
            try:
                e=json.loads(line)
            except ValueError:
                continue
            kind=e.get("type")
            if kind=="thread.started":
                tids.append(e["thread_id"])
            elif kind=="turn.completed":
                usage.append(e["usage"])
            elif kind=="item.started" and e.get("item",{}).get("type") not in ("agent_message","reasoning","todo_list"):
                tools.append(e["item"]["type"])
        seconds=round(time.monotonic()-tic,3)
        write(dest/"status.json",dict(exit_code=proc.returncode,seconds=seconds,usage=usage,tools=tools,
                                      resume=resume,threads=[digest(t) for t in tids]))
        if (proc.returncode or not output.is_file() or not usage or tools or len(tids)!=1
                or (resume and tids[0]!=self.tid)):
            raise RuntimeError("Invalid or interrupted CLI response. Inspect "+str(dest))
        if not resume:
            self.tid=str(uuid.UUID(tids[0]))
            self.identity=dict(thread_digest=digest(self.tid),model=self.model or "cli-default",
                               transport="codex-exec",sandbox="readOnly")
            write(self.dest/"session.json",self.identity)
            with os.fdopen(os.open(self.dest/".local-thread",os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as key:
                key.write(self.tid)
        raw=output.read_text()
        if len(raw)>40000:
            raise ValueError("Modeler response too large")
        answer=parse(raw)
        write(dest/"reply.json",answer)
        return answer,dict(**self.identity,turn_digest=digest([self.tid,packet["round"],digest(request),answer]),
                           usage=usage[-1],seconds=seconds,tools=tools,resumed=resume)

    def __exit__(self,*exc):
        self.tmp.cleanup()
