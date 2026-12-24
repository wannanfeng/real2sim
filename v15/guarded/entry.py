"""Default single-owner controller with pre-solve protection of measured landmarks."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,sha
from v12 import driver
from v13 import cli
from .. import entry as original
from .manager import Manager

HERE=Path(__file__).resolve().parent
VERSION='EvidenceReplay-15.1'
POLICY=dict(original.POLICY,version=VERSION,
    operators=[*original.POLICY['operators'],'static landmark projection','isolated settled-pose veto'],
    protection='Use overhead features to project grasp candidates. Test independent wrist landmarks and settled poses. Preserve every earlier protected observation during complete validation.')

def option(args,name):
    for i,key in enumerate(args):
        if key==name and i+1<len(args):return args[i+1]
        if key.startswith(name+'='):return key.split('=',1)[1]

def dispatch(argv):
    args=list(argv)
    if not args:return original.dispatch(args)
    inspect=args[0] in ('audit','report','resume','review','export')
    folder=option(args,'--out')
    file=Path(folder)/'protocol.json' if folder else None
    plan=load(file) if inspect and file and file.is_file() else None
    if '--v15-0' in args or inspect and (not plan or plan.get('version')!=VERSION):
        args=[x for x in args if x!='--v15-0']
        archive=HERE/'previous.py'
        if plan and plan.get('code',{}).get('pipeline.py')==sha(archive):
            current=driver.pins
            def historical():return {**current(),'pipeline.py':sha(archive)}
            with patch.object(driver,'pins',historical):return original.dispatch(args)
        return original.dispatch(args)
    if args[0] not in ('repair','plan','preflight','run','replay') and not inspect:
        return original.dispatch(args)
    legacy=('--v14','--v13','--v12','--v11','--v10','--v9','--v8','--legacy','--panel')
    if any(a.split('=')[0] in legacy for a in args):return original.dispatch(args)
    counts=[]
    for i,key in enumerate(args):
        if key in ('--shots','--shot'):
            for token in args[i+1:]:
                if not token.isdigit():break
                counts.append(int(token))
        elif key.startswith(('--shots=','--shot=')):counts.append(int(key.split('=',1)[1]))
    if counts and counts!=[1]:return original.dispatch(args)
    pins=cli.pins
    def extended():
        return {**pins(),**{str(p.relative_to(ROOT)):sha(p) for p in sorted(HERE.glob('*.py'))}}
    # Preserve the existing opt-in development cache. Pass the argument to the
    # underlying CLI only after selecting this single-owner protocol.
    cache=option(args,'--reuse-physics')
    run=cli.dispatch
    if cache is not None:
        if args[0] not in ('repair','resume'):raise ValueError('Only a calibration repair can reuse physics')
        if '--reuse-physics' in args:
            i=args.index('--reuse-physics')
            del args[i:i+2]
        else:args.remove('--reuse-physics='+cache)
    def forward(opts):
        if cache is not None:
            if cli.VERSION!=VERSION:raise ValueError('Calibration reuse requires a single registered owner')
            opts=[*opts,'--reuse-physics',cache]
        return run(opts)
    with ExitStack() as ctx:
        for mod,field,value in [(original,'VERSION',VERSION),(original,'POLICY',POLICY),
                                (original,'Manager',Manager),(cli,'pins',extended),(cli,'dispatch',forward)]:
            ctx.enter_context(patch.object(mod,field,value))
        return original.dispatch(args)
