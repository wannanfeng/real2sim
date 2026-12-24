"""Isaac-side runner. Called in a fresh process by pipeline.py."""
import sys,os
from pathlib import Path
mode,destination,gpu,act=sys.argv[1:];gpu=int(gpu);sys.argv=sys.argv[:1]
out=Path(destination)
import torch
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,width=1280,height=720,
    renderer='RaytracedLighting',anti_aliasing=2,extra_args=['--/app/hangDetector/timeout=1800','--/app/asyncRendering=false']))
try:
    import carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from common import *
    from replay import solve
    from press_env import World
    from adapt import commands,return_home
    from evaluate import evaluate,verify
    from make_scene import export

    def online(f,check_reference=True):
        saved=np.load(f/'states.npz');sim=World();cfg=load(f/'config.json')
        q0=saved['q'][0]
        if check_reference:
            np.testing.assert_array_equal(saved['commands'],np.load(D/'final/states.npz')['commands'])
            np.testing.assert_array_equal(np.load(f/'substeps.npz')['pose'],np.load(D/'final/substeps.npz')['pose'])
            print('REFERENCE MATCH',flush=True)
        try:
            first=sim.reset(cfg['layout'],q0)
            np.testing.assert_array_equal(first['pose'],saved['pose'][0])
            poses=saved['pose']
            for i,a in enumerate(saved['commands'],1):
                obs=sim.step(a)
                np.testing.assert_array_equal(obs['pose'],poses[i])
            assert obs['events']==load(f/'switches.json')['events']
            print('ONLINE MATCH',len(poses),flush=True)
        finally:sim.close()

    def calibrate_control():
        # Explicit, finite search over a single shared rule. No object targets, no windowed corrections.
        for k in ['direct','measured']:
            solve(out/k,k,extend=False);evaluate(out/k)
        tried=[]
        candidates=[(.50,12.),(.60,11.),(.55,12.),(.61,13.)]
        for n,(blend,limit) in enumerate(candidates):
            rec=dict(load(J/'demo.json'),axis='Z',blend=blend,limit_mm=limit)
            f=out/f'candidate_{n:02d}'
            solve(f,recipe=rec)
            m=evaluate(f)
            ok=m['count_order_ok'] and m['fully_released'] and m['local_return_ok'] and m['ledger_counts']['mismatch']==0 and max(m['max_tcp_error_mm'])<11.1
            tried.append(dict(recipe=rec,sequence=m['sequence'],checks=m['ledger_counts'],accepted=bool(ok)))
            dump(out/'iterations.json',tried)
            if ok:
                f.rename(out/'final')
                return rec
        raise RuntimeError('No candidate passed the declared requirements. See iterations.json.')

    def main():
        if mode in ('construct','console'):
            q0,a=commands();actions=return_home(a,q0);layout=load(J/'layout.json');params=load(J/'world.json')
            env=World(params)
            try:
                obs=env.reset(layout,q0,out/'construction.usdc')
                if mode=='console':
                    import code
                    code.interact('state = env.step(actions[0])   |   Ctrl+D exits',local=locals())
                else:
                    dump(out/'config.json',dict(params=params,layout=layout))
                    np.savez_compressed(out/'states.npz',q=q0[None],pose=obs['pose'][None],tcp=obs['tcp'][None])
                    export(out);(out/'replay.usdc').rename(out/'initial_visual.usdc')
            finally:env.close()
            return
        f=out/'final' if mode=='loop' else out
        if mode=='loop':
            rec=calibrate_control()
            solve(out/'skip','skip',recipe=rec);evaluate(out/'skip')
            p=load(J/'world.json');p['stiffness']*=3
            solve(out/'stiff','stiff',params=p,recipe=rec);evaluate(out/'stiff')
            from validations import interventions
            interventions(out)
        else:
            custom=np.load(act,allow_pickle=False) if mode=='custom' else None
            if custom is not None and (custom.ndim!=2 or custom.shape[1]!=14 or not len(custom) or not np.isfinite(custom).all()):
                raise ValueError('custom actions must be a finite, nonempty [N,14] array')
            par=load(J/'world.json')
            if mode=='stiff':par['stiffness']*=3
            solve(f,mode,extend=mode not in ('direct','measured','custom'),custom=custom,params=par)
            if custom is None:evaluate(f)
        if mode in ('test','loop','replay','physics'):verify(f)
        if mode in ('test','loop'):online(f,check_reference=mode=='test' or load(f/'config.json')['adapter']==load(J/'demo.json'))
        export(f)
        if mode in ('loop','replay','custom') and not (mode=='loop' and os.environ.get('R2S_PRESS_HEADLESS')=='1'):
            from views import capture
            capture(app,f,'wide')
            if mode!='custom':
                for key in ['top','profile','wrist']:capture(app,f,key,0,310)
        print('Results',f,flush=True)
    main()
    print('PRESS_OK',mode,flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
