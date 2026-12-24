"""One read-only Codex CLI thread per role. The second turn resumes the exact first thread."""
import json
import os
import signal
import subprocess
import tempfile
import time

from experiments.io import digest,load,parse,write
from multidemo.contract import FIELDS

COMPONENTS=("base","cap","drive")
INSTRUCTION="""Act as a robotics modeling expert. Use only the supplied calibration measurements.
Do not call any tools, inspect files, search the web, contact anyone or request further data.
Produce only the requested English JSON. Use SI units. The task is Press By Number with two YAM arms.
Each free base has a spring-loaded sliding cap. All three buttons share one set of six unknown
physical coefficients. Preserve official asset geometry, the fixed collision derivation, robot inputs,
each initial layout and trigger thresholds. The three bases and caps are distinct physical bodies.
There is no direct switch telemetry. Real press attempts are derived from measured load and tool
proximity. Per-stage travel, tilt and drift are simulated, not measured on hardware.
Use the signed motion and per-object diagnostics to infer plausible parameter ranges. Explain what
supports each change, object-specific conflicts, weak evidence and any unresolved failures. Nominal,
previous and transferred models are automatically retained as fallback candidates. Do not propose
a copy of an existing candidate. Propose complete numerical values, including unchanged fields.
Do not tune to episode IDs or individual contacts. Do not claim physical identifiability from replay.
The outcome metric is computed independently by Python after the solver finishes.
"""


def schema(count):
    def record(fields):
        return dict(type="object",required=list(fields),properties=fields,additionalProperties=False)
    model=record({k:dict(type="number") for k in FIELDS})
    return record(dict(rationale={"type":"string"},
                       evidence=record({k:{"type":"string"} for k in COMPONENTS}),
                       models=dict(type="array",minItems=count,maxItems=count,items=model)))


def prompt(packet):
    directive=("You are the sole reconstruction expert for one demonstration. Learn a model for this scene. "
               "Include the stable object IDs in your evidence." if packet["role"]=="expert" else
               "You are the master for this split. Reconcile the independent expert histories by component. "
               "Use each expert's successes AND failures and joint tests of the local winners. Identify which "
               "episodes constrain each parameter and resolve conflicts with evidence, avoiding blind averaging. "
               "Propose a single shared physical world per candidate.")
    return (INSTRUCTION+directive+"\nReturn exactly "+str(packet["count"])+" distinct new candidates. "
            "On follow-up rounds, use the latest physics feedback to revise the hypotheses.\n"
            +json.dumps(packet,allow_nan=False,separators=(",",":")))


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
        write(schema_path,schema(packet["count"]))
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
        if len(raw)>24000:
            raise ValueError("Modeler response too large")
        answer=parse(raw)
        write(dest/"reply.json",answer)
        return answer,dict(**self.identity,turn_digest=digest([self.tid,packet["round"],digest(request),answer]),
                           usage=usage[-1],seconds=seconds,tools=tools,resumed=resume)

    def __exit__(self,*exc):
        self.tmp.cleanup()
