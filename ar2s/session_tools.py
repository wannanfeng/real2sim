"""Local MCP tools for the single modeling owner, isolated to one experiment.

The server only handles transport. Each request runs in a fresh, unprivileged
Linux process with Landlock for filesystem access and seccomp for networking
and cross-process operations. No changes are made to the parent Python process.
"""
import base64
import ctypes
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]
EXTRA = PROJECT / 'vendor'
SYSTEM_READ = ('/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache', '/etc/localtime',
               '/etc/alternatives', '/etc/fonts', '/etc/mime.types', '/dev/zero',
               '/dev/random', '/dev/urandom', '/proc/cpuinfo', '/proc/meminfo',
               '/sys/devices/system/cpu', EXTRA)
TOOLS = [
    dict(name='run', description='Run a shell command in your modeling workspace. Use Bash, Python, NumPy, SciPy, FFmpeg and files. Read the supplied local evidence. Write analysis scripts, images, models and other artifacts here. Commands do not share a shell. No network.',
         inputSchema={'type':'object', 'properties':{'command':{'type':'string'}}, 'required':['command']}),
    dict(name='view_image', description='Inspect a local PNG or JPEG image, e.g. a contact sheet, camera frame or a plot you generated.',
         inputSchema={'type':'object', 'properties':{'path':{'type':'string'}}, 'required':['path']})
]


def sandbox(workspace, roots):
    """Apply a deny-by-default filesystem policy for this tool and descendants."""
    if not sys.platform.startswith('linux') or os.uname().machine not in {'x86_64','aarch64'}:
        raise RuntimeError('The local tool bridge needs Linux x86_64 or aarch64')
    lib = ctypes.CDLL(None, use_errno=True)
    sec = ctypes.CDLL('libseccomp.so.2')
    def require(ok):
        if not ok:
            raise RuntimeError('Cannot isolate the modeling tools on this host')
    abi = lib.syscall(444, 0, 0, 1)  # landlock_create_ruleset, query ABI
    require(abi >= 3)  # includes TRUNCATE
    require(lib.prctl(38, 1, 0, 0, 0) == 0)  # PR_SET_NO_NEW_PRIVS
    mask = ctypes.c_uint64((1 << 15)-1)
    policy = lib.syscall(444, ctypes.byref(mask), ctypes.sizeof(mask), 0)
    require(policy >= 0)
    read = 1|4|8  # execute, read file, read directory
    write = 2|16|32|128|256|4096|8192|16384  # regular paths only
    def grant(path, rights):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            if not Path(path).is_dir():
                rights &= (1|2|4|16384)
            rule = (ctypes.c_uint64 * 2)(rights,fd)
            require(lib.syscall(445,policy,1,ctypes.byref(rule),0)==0)
        finally:
            os.close(fd)
    try:
        for path in SYSTEM_READ:
            if Path(path).exists():
                grant(path,read)
        # Python's import machinery must list the source root to discover
        # explicitly supplied modules. Directory listing grants no file reads.
        if any(PROJECT in Path(path).parents for path in roots):
            grant(PROJECT,8)
        for path in roots:
            grant(path,read)
        grant('/dev/null',read|2|16384)
        grant(workspace,read|write)
        require(lib.syscall(446,policy,0)==0)
    finally:
        os.close(policy)

    # No network connections, privileged namespace operations or process control
    # outside this command. Timeout handling is done by the supervising server.
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    profile = sec.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    require(bool(profile))
    try:
        for name in ('socket connect bind listen accept accept4 ptrace process_vm_readv '
                     'process_vm_writev pidfd_getfd pidfd_send_signal kill tkill tgkill '
                     'rt_sigqueueinfo rt_tgsigqueueinfo setsid setpgid mount umount2 '
                     'unshare setns bpf perf_event_open io_uring_setup').split():
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number >= 0:
                require(sec.seccomp_rule_add(profile,0x50000|errno.EPERM,number,0)==0)
        require(sec.seccomp_load(profile)==0)
    finally:
        sec.seccomp_release(profile)


def child(roots):
    job = json.load(sys.stdin)
    sandbox(Path.cwd(),roots)
    tool = job['name']
    args = job['arguments']
    if tool == 'run':
        os.execv('/bin/bash',['bash','--noprofile','--norc','-c',args['command']])
    elif tool == 'view_image':
        with Path(args['path']).open('rb') as f:
            image = f.read(10*1024*1024+1)
        if len(image)>10*1024*1024:
            raise ValueError('Use a smaller image')
        if image.startswith(b'\xff\xd8\xff'):
            mime = 'image/jpeg'
        elif image.startswith(b'\x89PNG\r\n\x1a\n'):
            mime = 'image/png'
        else:
            raise ValueError('Expected PNG or JPEG')
        print(json.dumps(dict(type='image', mimeType=mime, data=base64.b64encode(image).decode('ascii'))))
    else:
        raise ValueError('Unknown tool')


def call(workspace, roots, params):
    env = dict(PATH='/usr/bin:/bin:/usr/local/bin', HOME=str(workspace),
               TMPDIR=str(workspace), LANG='C.UTF-8', PYTHONDONTWRITEBYTECODE='1',
               PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join(['/usr/lib/python3/dist-packages']))
    with tempfile.TemporaryFile() as out:
        p=subprocess.Popen([sys.executable,'-I','-S','-B',str(HERE),'child',json.dumps(roots)],
                           cwd=workspace, env=env, start_new_session=True,
                           stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT)
        timed_out=False
        try:
            p.communicate(json.dumps(params).encode(),timeout=115)
        except subprocess.TimeoutExpired:
            timed_out=True
        finally:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        out.seek(0)
        if params['name']=='view_image' and p.returncode==0:
            return dict(content=[json.load(out)])
        raw=out.read(32001)
        text=raw[:32000].decode('utf8',errors='replace')
        if len(raw)>32000:
            text+='\n[Output truncated. Use head, sed or a local file to select the relevant lines.]'
        status='Timed out' if timed_out else f'Exit {p.returncode}'
        return dict(content=[dict(type='text',text=status+'\n'+text)],isError=bool(p.returncode))


def serve(workspace,roots):
    for line in sys.stdin:
        msg = json.loads(line)
        if 'id' not in msg:
            continue
        method=msg['method']
        params=msg.get('params',{})
        result={'jsonrpc':'2.0','id':msg['id']}
        if method=='initialize':
            result['result']=dict(protocolVersion=params['protocolVersion'],
                                  capabilities={'tools':{}},
                                  serverInfo={'name':'modeling','version':'1.0'})
        elif method=='ping':
            result['result']={}
        elif method=='tools/list':
            result['result']=dict(tools=TOOLS)
        elif method=='tools/call':
            try:
                result['result']=call(workspace,roots,params)
            except (KeyError,ValueError,RuntimeError,OSError,TypeError) as exc:
                result['result']=dict(isError=True,content=[dict(type='text',text=type(exc).__name__)])
        else:
            result['error']={'code':-32601,'message':'Method not found'}
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='child':
        child(json.loads(sys.argv[2]))
    elif sys.argv[1]=='serve':
        serve(Path(sys.argv[2]),json.loads(sys.argv[3]))
