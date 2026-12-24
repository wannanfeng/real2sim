"""Versioned public entry. Keep previous single- and multi-owner studies auditable."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from experiments.io import ROOT,load,sha
from v12 import driver
from v13 import cli,lab,manager,calibration,calib_planes
from v14 import registration,visibility
from v14.loop import entry as previous
from . import construction,transport,audit,screen
from .runner import Manager

VERSION='EvidenceReplay-15.0'
HERE=Path(__file__).resolve().parent
POLICY=dict(previous.POLICY,version=VERSION,
    bootstrap='Shared authoring and readback for SDK props and YAM fingers. Search the assigned recording only. Full isolated verification for every proposed finalist.',
    recovery='Coarse screening, compatible object-level pooling, isolated ranking, mandatory frame-by-frame identity with logged replay and protected rollback.',
    operators=['F0 support and landmarks','first measured contact','source partition','passive contact response','repeated interaction screening','isolated replay'])

def archived(args,plan):
    args=[x for x in args if x!='--v14']
    entry=HERE/'archive/pipeline.py'
    if plan and plan.get('code',{}).get('pipeline.py')==sha(entry):
        pins=driver.pins
        def original():return dict(pins(),**{'pipeline.py':sha(entry)})
        with patch.object(driver,'pins',original):return previous.dispatch(args)
    return previous.dispatch(args)

def dispatch(argv):
    args=list(argv)
    if not args:return previous.dispatch(args)
    def value(key):
        for k,a in enumerate(args):
            if a==key and len(args)>k+1:return args[k+1]
            if a.startswith(key+'='):return a.split('=',1)[1]
    action=args[0]
    folder=value('--out')
    inspect=action in ('audit','review','resume','report','export')
    path=Path(folder)/'protocol.json' if folder else None
    plan=load(path) if inspect and path and path.is_file() else None
    if inspect and (not plan or plan.get('version')!=VERSION):return archived(args,plan)
    legacy=('--v14','--v13','--v12','--v11','--v10','--v9','--v8','--legacy','--panel','--reuse-physics')
    if any(a.split('=')[0] in legacy for a in args):return archived(args,plan)
    if action not in ('repair','replay','plan','run','preflight') and not inspect:return previous.dispatch(args)
    shots=[]
    for ix,key in enumerate(args):
        if key in ('--shots','--shot'):
            for val in args[ix+1:]:
                if not val.isdigit():break
                shots.append(int(val))
        if key.startswith(('--shots=','--shot=')):shots.append(int(key.split('=')[1]))
    if shots and shots!=[1]:return previous.dispatch(args)
    if action in ('run','plan') and not shots:args+=['--shots','1']
    if action in ('run','repair') and not value('--backend'):args+=['--backend','python']
    if action in ('repair','replay') and not any(a.split('=')[0] in ('--nominal','--environment','--configuration') for a in args):
        args.append('--nominal')
    file=value('--configuration')
    if action=='replay' and file and load(file)['config']['recipe']['build'].get('geometry')!=construction.BUILD['geometry']:
        return previous.dispatch(args)
    pins=cli.pins
    def extended():
        files=[*HERE.glob('*.py'),HERE/'cook-plan.json',*ROOT.glob('v14/*.py'),*ROOT.glob('v14/loop/*.py')]
        return {**pins(),**{str(f.relative_to(ROOT)):sha(f) for f in files}}
    with ExitStack() as ctx:
        def bind(o,k,v):ctx.enter_context(patch.object(o,k,v))
        bind(cli,'VERSION',VERSION)
        bind(cli,'POLICY',POLICY)
        bind(cli,'pins',extended)
        bind(manager,'Manager',Manager)
        bind(lab.graph_observation,'refine',visibility.refine)
        bind(calib_planes,'observations',registration.observations)
        bind(calib_planes,'METHOD','F0 wrist depth and cross-validated worktop edge v2')
        bind(calibration,'NOTE','Depth and rear edge are checked on separate held-out samples. The camera correction does not alter robot motion.')
        calibration._local.cache_clear()
        ctx.callback(calibration._local.cache_clear)
        default=lab.configuration
        def configuration(env,fit=None,recipe=None,policy='original'):
            return default(env,fit,recipe if recipe is not None else construction.DEFAULT,policy)
        bind(lab,'configuration',configuration)
        bind(cli,'Isaac',transport.Isaac)
        from types import SimpleNamespace
        bind(lab,'assets',SimpleNamespace(evaluate=audit.preflight))
        bind(lab,'construction',construction)
        bind(lab,'build',audit)
        return cli.dispatch(args)
