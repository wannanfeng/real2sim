"""Codex CLI adapter. Public generation only. No verifier imports or reward access."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from .candidate import BOUNDS, SHIFT, check, probe
from .io import ROOT, load, sha, write

HERE = Path(__file__).parent
PROMPT = """Work only inside this directory. Ignore other projects, hidden evaluations,
network resources and prior solutions. Study input.json and the 30 Hz robot measurements
in signals.npz (q=follower, a=leader, optional v=velocity, optional e=effort, t=time; joint angles in radians,
two arms with six joints and normalized opening each). Use English. Estimate uncertain
contact parameters and initial xy offsets only. Prefer nominal values for unidentifiable
quantities. Keep the fixed official source geometry and robot commands unchanged.
Write only candidate.json as {"params": {}, "offsets_mm": {}} with optional allowed
entries inside each dictionary. Offsets are [dx, dy] in millimeters, in [-25,25] per axis.
No other fields, code, object poses over time, scores or final-state targets. If present,
read SKILL.md as method guidance within this contract. If present, run python probe.py
for approximate static checks. The probe is not a simulation.
If physics_priors.json is provided, use its material and unit restrictions. Its analogue
values only suggest a calibration search order. Never override an official value. If feedback.json exists,
inspect the previous public result and correct supported errors. Do not infer unavailable
ground truth. A short rationale in the final message is sufficient."""


def stage(folder, job, settings, layout, signals):
    case, mode = job["case"], job["condition"]
    folder.mkdir(parents=True, exist_ok=False)
    packet = dict(case=case, control=mode["control"], initial_layout_mm_deg=layout,
                  bounds=BOUNDS[case], offset_keys=SHIFT[case],
                  nominal={k: settings[k] for k in BOUNDS[case]},
                  task={"17-170": "Press middle twice, confirm, left once, then confirm.",
                        "20-238": "Move the strip, transfer the adapter and seat it in socket three."}[case])
    write(folder/"input.json", packet)
    # Repack only measured arrays. No adjacent dataset files or object reference tracks.
    import numpy as np
    with np.load(signals, allow_pickle=False) as z:
        np.savez(folder/"signals.npz", **{k: z[k] for k in ("q", "a", "v", "e", "t") if k in z})
    if mode.get("skill"):
        shutil.copyfile(HERE/"public_skill.md", folder/"SKILL.md")
    if mode.get("tools"):
        shutil.copyfile(HERE/"candidate.py", folder/"probe.py")
        shutil.copyfile(HERE/"physics_priors.json", folder/"physics_priors.json")
    (folder/"request.txt").write_text(PROMPT)
    return {f.name: sha(f) for f in sorted(folder.iterdir())}


def argv(workspace, model):
    return ["codex", "exec", "--cd", str(workspace), "--json", "--ephemeral",
            "--sandbox", "workspace-write", "--ignore-user-config", "--skip-git-repo-check",
            *(["--model", model] if model != "cli-default" else []), "-"]


def invoke(folder, log, model, seconds):
    """One fresh CLI call. Enforce wall time on the process group, record usage post-turn."""
    start = time.monotonic()
    timed_out = False
    with (log.with_suffix(".jsonl").open("xb") as stream,
          log.with_suffix(".stderr").open("xb") as errors):
        proc = subprocess.Popen(argv(folder, model), cwd=folder, stdout=stream, stderr=errors,
                                stdin=subprocess.PIPE, start_new_session=True)
        try:
            proc.communicate(input=PROMPT.encode(), timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    tokens, cached, turns, tools = 0, 0, 0, 0
    bad = False
    for line in log.with_suffix(".jsonl").read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
            if event.get("type") == "turn.completed":
                usage = event["usage"]
                counts = [usage[k] for k in ("input_tokens", "output_tokens")]
                if any(type(x) is not int or x < 0 for x in counts):
                    raise ValueError("Invalid usage")
                tokens += sum(counts)
                cached += usage.get("cached_input_tokens", 0)
                turns += 1
            elif event.get("type") == "turn.failed":
                bad = True
            elif event.get("type") == "item.completed" and event.get("item", {}).get("type") in (
                    "command_execution", "mcp_tool_call", "web_search", "file_change"):
                tools += 1
        except (ValueError, TypeError, AttributeError, KeyError):
            bad = True
    ok = proc.returncode == 0 and not timed_out and not bad and turns > 0
    return dict(seconds=time.monotonic()-start, exit=proc.returncode, timeout=timed_out,
                tokens=tokens, cached_tokens=cached, usage_known=turns > 0 and not bad,
                turns=turns, tool_events=tools, ok=ok)


def generate(folder, job, budget, model):
    """Bounded rounds. Only the last submitted candidate is eligible."""
    mode = job["condition"]
    case = job["case"]
    if mode["backend"] == "fixed":
        return check(case, mode["candidates"][case]), [], None
    start = time.monotonic()
    calls = []
    value = last = feedback = None
    for r in range(mode["rounds"]):
        remaining = budget["wall_s"] - (time.monotonic()-start)
        if remaining <= 0:
            return None, calls, "wall_budget"
        work = folder/f"round-{r+1}"
        shutil.copytree(folder/"public", work)
        if feedback is not None:
            write(work/"feedback.json", feedback)
        if last is not None:
            write(work/"candidate.json", last)
        result = invoke(work, folder/f"call-{r+1}", model, remaining)
        calls.append(result)
        write(folder/f"usage-{r+1}.json", result)
        if not result["ok"]:
            return None, calls, "timeout" if result["timeout"] else "harness_error_or_missing_usage"
        if sum(x["tokens"] for x in calls) > budget["tokens"]:
            return None, calls, "token_budget"
        if time.monotonic()-start > budget["wall_s"]:
            return None, calls, "wall_budget"
        try:
            f = work/"candidate.json"
            if work.is_symlink() or f.is_symlink() or not f.is_file() or f.stat().st_size > 8192:
                raise ValueError("Expected a regular candidate.json up to 8192 bytes")
            value = check(case, load(f))
            last = value
            feedback = dict(contract="valid")
            if mode.get("tools"):
                defaults = load(folder/"public/input.json")["nominal"]
                feedback["static_probe"] = probe(case, value, defaults)
        except (TypeError, ValueError, OSError, OverflowError, RecursionError) as e:
            value = None
            feedback = dict(contract="invalid", reason=str(e)[:250])
        write(folder/f"public-result-{r+1}.json", feedback)
        if value is not None and mode.get("stop_when_valid", False):
            break
    return value, calls, None if value is not None else "invalid_candidate"
