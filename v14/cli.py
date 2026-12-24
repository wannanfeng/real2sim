"""Versioned single-recording extensions to EvidenceReplay. Other studies retain their original controller."""
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
from experiments.io import ROOT,load,sha,write
from v12 import driver
from v13 import cli,lab,manager,calibration,calib_planes
from . import feedback,registration,construction,transport
from .manager import Manager
from . import visibility

BASE=Path(__file__).resolve().parent
VERSION="EvidenceReplay-14.0"
POLICY=dict(cli.POLICY,version=VERSION,roles="One modeling owner with no handoff or separate master",
    bootstrap="Static hypotheses from one recording. At most two rounds of 18 screening cells for a pressure panel. Full isolated replay required.",
    sensors="Desk depth and cross-validated rear-edge projection from the first frame. No changes to the robot or video.",
    priority="Source, collision and registration failures precede coefficient identification. Check repeated contacts across windows.")

def value(args,key):
    if key not in args:return None
    i=args.index(key)
    return args[i+1] if i+1<len(args) else None

def historical(args,plan):
    archive=BASE/'previous_pipeline.py'
    if plan and plan.get('code',{}).get('pipeline.py')==sha(archive):
        old=driver.pins
        def pins():
            return dict(old(),**{'pipeline.py':sha(archive)})
        with patch.object(driver,'pins',pins):return cli.dispatch(args)
    return cli.dispatch(args)

def dispatch(argv):
    args=list(argv)
    if not args:return cli.dispatch(args)
    if args[0]=='lessons':
        import argparse,json
        p=argparse.ArgumentParser(description='Summarize failures from verified calibration receipts only.')
        p.add_argument('studies',type=Path,nargs='+')
        p.add_argument('--out',type=Path)
        a=p.parse_args(args[1:])
        result=feedback.history(a.studies)
        if a.out:write(a.out,result)
        print(json.dumps(result,indent=2))
        return 0
    if '--v13' in args:return historical([a for a in args if a!='--v13'],None)
    dest=value(args,'--out')
    existing=args[0] in ('audit','resume','export','report','review')
    plan=load(Path(dest)/'protocol.json') if existing and dest and (Path(dest)/'protocol.json').exists() else None
    registered=bool(plan and plan.get('version')==VERSION)
    if not registered and (existing or '--shots' in args or '--shot' in args or '--reuse-physics' in args or
            args[0] not in ('repair','replay','run','preflight') or (args[0]=='run' and '--episode' not in args)
            or any(a in args for a in ('--legacy','--panel','--v8','--v9','--v10','--v11','--v12'))):
        return historical(args,plan)
    task=int(plan['task'] if registered else (value(args,'--task') or 17))
    if not registered and args[0]=='replay':
        file=value(args,'--configuration')
        if not file or load(file).get('config',{}).get('recipe',{}).get('build')!=construction.DEFAULT['build'] and task==17:
            return historical(args,None)
    if not registered and args[0] in ('run','repair'):
        if '--backend' not in args:args+=['--backend','python']
        if '--environment' not in args and '--nominal' not in args:args.append('--nominal')
    old=cli.pins
    def pins():
        result=old()
        result.update({str(f.relative_to(ROOT)):sha(f) for f in BASE.glob('*.py')})
        return result
    with ExitStack() as ctx:
        def bind(o,k,v):ctx.enter_context(patch.object(o,k,v))
        bind(cli,'pins',pins)
        bind(cli,'VERSION',VERSION)
        bind(cli,'POLICY',POLICY)
        bind(manager,'Manager',Manager)
        bind(lab.graph_observation,'refine',visibility.refine)
        bind(calib_planes,'observations',registration.observations)
        bind(calib_planes,'METHOD','F0 wrist depth and cross-validated worktop edge v2')
        bind(calibration,'NOTE','Depth and rear edge are checked on separate held-out samples. The camera correction does not alter robot motion.')
        calibration._local.cache_clear()
        ctx.callback(calibration._local.cache_clear)
        if task==17:
            default=lab.configuration
            def configuration(env,fit=None,recipe=None,policy='original'):
                return default(env,fit,recipe if recipe is not None else construction.DEFAULT,policy)
            bind(lab,'configuration',configuration)
            bind(cli,'Isaac',transport.Isaac)
            bind(lab,'construction',construction)
            bind(lab,'build',construction)
        return cli.dispatch(args)
