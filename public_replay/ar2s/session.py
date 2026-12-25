"""One Codex CLI thread with calibration tools. Replay audits never call this module."""
from collections import Counter
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from .source import sha

def digest(v):
    import hashlib
    return hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()

def parse(s):
    return json.loads(s)
from . import session_tools as bridge


class SessionError(RuntimeError):
    """Only public diagnostics and a verified session ID may cross the log boundary."""
    def __init__(self, message, meta=None):
        super().__init__(message)
        self.meta = meta or {}


def _tools(workspace, roots):
    # All project actions run within the two registered tools. The model has
    # neither a host shell nor a writable project tree. No external MCP servers.
    args = ['-I', '-B', '-S', str(bridge.HERE), 'serve', str(workspace), json.dumps(roots)]
    flags = ['-c', 'approval_policy="never"']
    for feature in ('shell_tool', 'unified_exec', 'apps', 'plugins', 'view_image'):
        flags += ['--disable', feature]
    for key, value in {
        'command': sys.executable, 'args': args, 'required': True,
        'tool_timeout_sec': 125, 'enabled_tools': ['run', 'view_image'],
        'tools.run.approval_mode': 'approve',
        'tools.view_image.approval_mode': 'approve',
    }.items():
        flags += ['-c', 'mcp_servers.modeling.' + key + '=' + json.dumps(value, ensure_ascii=False)]
    return flags


def _command(workspace, roots, model, thread, images):
    args = ['codex', '--no-daemon', '-a', 'never', 'exec', '--sandbox', 'read-only',
            '--skip-git-repo-check', '--ignore-user-config', '--json']
    args += _tools(workspace, roots)
    if thread is not None:
        # No --last and no silent substitution of an unrelated session.
        args += ['resume', str(uuid.UUID(thread)), '-c', 'approval_policy="never"']
    if model:
        args += ['--model', model]
    # Using equals prevents the variadic flag from consuming the UUID or "-".
    args += ['--image=' + str(p) for p in images]
    return args + ['-']


def _decode(events, thread, exit_code, seconds, model, attached, timed_out):
    messages, ids, turns, tools = [], [], [], []
    bridge_error = False
    for raw in events:
        try:
            event = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get('type')
        if kind == 'thread.started':
            ids.append(event.get('thread_id'))
        elif kind == 'turn.completed':
            turns.append(event.get('usage'))
        elif kind == 'item.completed':
            item = event['item']
            if item['type'] == 'agent_message' and item.get('phase') != 'commentary':
                messages.append(item['text'])
            if item['type'] != 'mcp_tool_call':
                continue
            name = item.get('tool')
            if item.get('server') != 'modeling' or name not in ('run', 'view_image'):
                raise SessionError('Unexpected modeling tool')
            result = item.get('result') or {}
            success = (item.get('status') == 'completed'
                       and not (result.get('isError') or result.get('is_error')))
            # Avoid saving shell commands, image bytes, tool output or stderr.
            tools.append(dict(name=name, success=success,
                              input_sha256=digest(item.get('arguments'))))
            if item.get('error') and 'approval' in str(item['error']).lower():
                bridge_error = True
    if len(ids) != 1 or not isinstance(ids[0],str):
        raise SessionError('Codex failed to start one thread. Check the CLI installation, login and local MCP support.')
    try:
        tid = str(uuid.UUID(ids[0]))
    except ValueError:
        raise SessionError('Invalid Codex thread identifier') from None
    if thread is not None and tid != thread:
        raise SessionError('The CLI resumed a different thread')
    usage = turns[-1] if turns else {}
    usage = {k:v for k,v in (usage or {}).items() if k.endswith('_tokens') and type(v) is int}
    meta = dict(transport='codex-exec', thread=tid, resumed=thread is not None, model=model or 'cli-default',
                sandbox='read-only + modeling workspace', seconds=seconds, usage=usage,
                tools=tools, tool_counts=dict(Counter(t['name'] for t in tools)),
                successful_tools=dict(Counter(t['name'] for t in tools if t['success'])),
                images=attached)
    if timed_out:
        raise SessionError('Codex modeling turn timed out',meta)
    if exit_code or len(turns)!=1 or not usage or not messages:
        raise SessionError('Codex did not complete one modeling turn',meta)
    if bridge_error:
        raise SessionError('The local modeling tool was unavailable under this CLI policy',meta)
    answer = messages[-1].strip()
    if answer.startswith(('```json\n','```\n')) and answer.endswith('```'):
        answer = answer.split('\n',1)[1][:-3].strip()
    try:
        parsed = parse(answer)
        if type(parsed) is not dict:
            raise ValueError
        meta['reply_sha256'] = digest(parsed)
    except (ValueError, OverflowError, RecursionError):
        raise SessionError('Codex final answer must be a single finite JSON object',meta) from None
    return parsed, meta


def ask(workspace, prompt, thread=None, *, model=None, timeout=600, images=(), read_roots=()):
    """Start/resume one owner. Images are presented on this turn and are readable by tools."""
    workspace = Path(workspace).resolve()
    if workspace in (Path('/'), Path.home().resolve()) or workspace in bridge.HERE.parents:
        raise ValueError('Use a dedicated modeling workspace')
    if timeout <= 0:
        raise ValueError('Positive turn timeout required')
    workspace.mkdir(exist_ok=True, parents=True)
    files = [Path(p).resolve(strict=True) for p in images]
    attached = [sha(p) for p in files]
    roots = sorted({str(Path(p).resolve(strict=True)) for p in [*read_roots, *files]})
    command = _command(workspace, roots, model, thread, files)
    # CLI credentials are never forwarded to the tool subprocesses.
    env = {k:v for k,v in os.environ.items() if k in (
        'PATH','HOME','USER','LOGNAME','SHELL','LANG','CODEX_HOME','AI_PFS_ROOT','OPENAI_API_KEY',
        'OPENAI_BASE_URL','HTTPS_PROXY','HTTP_PROXY','NO_PROXY','SSL_CERT_FILE','NODE_EXTRA_CA_CERTS')}
    preamble = (
        'Use the modeling MCP tools run (Bash, Python, FFmpeg) and view_image (PNG/JPEG) for local work. '
        'The workspace is writable and persists across turns. Supplied evidence paths are readable. '
        'You control the analysis, scratch files, and experiments. Report unavailable evidence honestly. '
        'Return exactly one JSON object as your final answer.\n')
    started=time.monotonic()
    timed_out=False
    with tempfile.TemporaryFile() as events:
        proc = subprocess.Popen(command,cwd=workspace,env=env,start_new_session=True,
                                stdin=subprocess.PIPE,stdout=events,stderr=subprocess.DEVNULL)
        try:
            proc.communicate((preamble + prompt).encode(),timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        events.seek(0)
        return _decode(events, thread, proc.returncode, round(time.monotonic()-started,3),
                       model, attached, timed_out)
