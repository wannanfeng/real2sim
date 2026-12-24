"""The modeler sees an allowlisted calibration packet. It never supplies an evaluation score."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from experiments.io import load, sha, write, parse, digest, ROOT
from .contract import SCRIPTS, FIELDS, RULE, check_plan
from .sampling import panel

PROMPT="""Act as a fresh Real2Sim modeler. Answer in English. All evidence you may use is below.
Do not call tools, read other directories, search, message anyone, change files, or seek test information.
You own the physical modeling hypotheses and candidate values. A trusted Python driver runs Isaac Sim 5.0,
240 Hz PhysX and independent verification. The task is Press By Number with two YAM arms, three free
button bases and spring-loaded sliding caps. Each base and cap uses a convex hull from the pinned SDK.
The two numeral pieces are passive. The spring drive is a linear force drive with positive preload.
The friction combiner is max if a material coefficient is at least 1, multiply otherwise. Dynamic friction
is 0.83 times static. Flat table, gravity and bounded wrist drives. Units are SI except explicit mm fields.
A global robot adapter already maps measured joint targets using a load-aware height correction.
You cannot edit this adapter, switch thresholds, geometry, initial layouts, timing, scores or trajectories.
Explain your mechanism and uncertainty, then propose exactly THREE distinct alternatives to the baseline,
each one shared across all calibration demonstrations. Keep changes physically plausible. Do not invent
measured values. Target repeatable trigger and release, correct arm and cap timing, minimum drift.
Only change fields from bounds. Omitted fields inherit nominal. Use small interpretable changes.
JSON only, no code fences or comments. Exactly {"rationale":"...","models":[{...},{...},{...}]}.
The three alternatives and nominal will be compared under the same fixed rule. Input follows.
"""


def issue(root,k,rows):
    selected=panel(root,17)["splits"][str(k)]["calibration"]
    if [r["episode"] for r in rows]!=selected:
        raise ValueError("Public packet exceeds authorized evidence")
    samples=[]
    for row in rows:
        src=root/"runs"/row["id"]
        packet=root/"packets"/str(row["episode"])
        data=load(src/"observation.json")
        s=load(src/"score.json")
        v=data["values"]
        stages=[]
        import numpy as np
        with np.load(src/"substeps.npz",allow_pickle=False) as z:
            strokes=z["stroke"]
            for i,(stage,anchor) in enumerate(zip(s["stages"],load(packet/"anchors.json")["windows"],strict=True)):
                a,b=stage["window"]
                target=anchor["button"]
                stages.append(dict(arm=anchor["side"],button=target,
                    real_peak_frame=anchor["peak_frame"],tip_z_mm=round(anchor["follower_tip_mm"][2],2),
                    radial_offset_mm=round(anchor["xy_residual_mm"],2),
                    simulated_contacts=stage["observed"],triggered=v[f"press_{i+1}_triggers"],
                    max_stroke_mm=round(float(strokes[(a-1)*8+1:b*8+1,target].max()),3)))
        samples.append(dict(source_episode=row["episode"],stages=stages,
                            base_drift_mm=v["max_base_drift_mm"],base_tilt_deg=v["max_tilt_deg"],
                            reset=v["reset_after_each"],unexpected_events=v["outside_pad_events"],
                            failures=s["failed"],score=s["score"]))
    packet=dict(task="Press By Number",world=load(SCRIPTS/"world.json"),bounds=FIELDS,
                controls=load(SCRIPTS/"demo.json"),ranking=RULE,base_drift_limit_mm=3.,
                event_tolerance_frames=3, observations=samples,
                note="Timing references use follower load peaks. No hardware switch readings.")
    dest=root/"author"/f"k{k}"
    write(dest/"input.json",packet)
    request=PROMPT+json.dumps(packet,allow_nan=False,separators=(",",":"))
    (dest/"request.txt").write_text(request,encoding="utf-8")
    write(dest/"receipt.json",dict(episodes=selected,request_sha256=sha(dest/"request.txt"),input_sha256=sha(dest/"input.json")))


def verify_packet(root,k):
    dest=root/"author"/f"k{k}"
    record=load(dest/"receipt.json")
    rows=load(dest/"input.json")["observations"]
    expected=panel(root,17)["splits"][str(k)]["calibration"]
    if (record["episodes"]!=expected or expected!=[x["source_episode"] for x in rows] or
        record["request_sha256"]!=sha(dest/"request.txt") or record["input_sha256"]!=sha(dest/"input.json")):
        raise ValueError("Modeler input mismatch")
    return dest


def call_cli(dest,model,seconds):
    # No resume/fork flags, no parent thread ids, no shared working directory.
    env={k:v for k,v in os.environ.items() if k in (
        "PATH","HOME","USER","LOGNAME","SHELL","LANG","CODEX_HOME","OPENAI_API_KEY",
        "OPENAI_BASE_URL","HTTPS_PROXY","HTTP_PROXY","NO_PROXY","SSL_CERT_FILE","NODE_EXTRA_CA_CERTS")}
    with tempfile.TemporaryDirectory(prefix="r2s-modeler-") as d:
        folder=Path(d)
        argv=["codex","exec","--cd",str(folder),"--json","--ephemeral","--sandbox","read-only",
              "--skip-git-repo-check","--ignore-user-config","--output-last-message",str(folder/"final.json")]
        if model:
            argv+=["--model",model]
        argv+=["-"]
        logdir=Path(tempfile.mkdtemp(prefix="attempt-",dir=dest))
        start=time.monotonic()
        with (logdir/"events.jsonl").open("xb") as log,(logdir/"stderr.log").open("xb") as err:
            proc=subprocess.Popen(argv,cwd=folder,env=env,start_new_session=True,
                                  stdin=subprocess.PIPE,stdout=log,stderr=err)
            try:
                proc.communicate((dest/"request.txt").read_bytes(),timeout=seconds)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        usage=[]
        tools=[]
        thread=None
        for line in (logdir/"events.jsonl").read_text(errors="replace").splitlines():
            try:
                event=json.loads(line)
            except ValueError:
                continue
            if event.get("type")=="thread.started":
                thread=event.get("thread_id")
            if event.get("type")=="turn.completed":
                usage.append(event["usage"])
            if event.get("type")=="item.started" and event.get("item",{}).get("type") in (
                    "command_execution","file_change","web_search","mcp_tool_call"):
                tools.append(event["item"]["type"])
        log=dict(seconds=time.monotonic()-start,cli_exit=proc.returncode,model=model or "cli-default",
                 thread_digest=digest(thread) if thread else None, usage=usage,tools=tools)
        write(logdir/"usage.json",log)
        final=folder/"final.json"
        if proc.returncode or not final.is_file() or not usage or tools:
            raise RuntimeError("Fresh modeler failed or invoked disallowed tools. Inspect "+str(logdir))
        answer=final.read_text()
        (logdir/"answer.txt").write_text(answer)
        if len(answer)>16384:
            raise ValueError("Model proposal too large")
        obj=check_plan(parse(answer))
        write(dest/"model.json",obj)
        return obj


def proposals(root,backend,model,seconds):
    def call(k):
        dest=verify_packet(root,k)
        if (dest/"model.json").is_file():
            return check_plan(load(dest/"model.json"))
        if backend=="codex":
            return call_cli(dest,model,seconds)
        raise FileNotFoundError("Waiting for model.json in "+str(dest))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        return dict(zip(["1","2","3"],pool.map(call,[1,2,3])))
