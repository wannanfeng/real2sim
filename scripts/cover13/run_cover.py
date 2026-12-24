"""Task 13 runner. Invoked from pipeline.py under Isaac Sim 5.0."""
import os,sys
from pathlib import Path
mode,destination,gpu,act=sys.argv[1:];gpu=int(gpu);sys.argv=sys.argv[:1]
out=Path(destination)
import torch
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,width=960,height=540,
    renderer='RaytracedLighting',anti_aliasing=2,extra_args=['--/app/hangDetector/timeout=1800','--/app/asyncRendering=false']))
try:
    import carb
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from base13 import *
    from motion import commands
    from environment import World
    from simulate import solve
    from scene13 import export
    from validate13 import same,intervention
    from evaluate13 import evaluate
    def online(f):
        saved=np.load(f/'states.npz')
        cfg=load(f/'config.json')
        same(f,D/'final')
        print('REFERENCE MATCH all 8592 substeps, poses, velocities, impulse matrices and targets',flush=True)
        print('ONLINE start',flush=True)
        env=World(cfg['params'])
        try:
            x=env.reset(cfg['layout'],saved['q'][0])
            p=saved['pose'];q=saved['q'];t=saved['tcp']
            np.testing.assert_array_equal(x['pose'],p[0])
            for i,a in enumerate(saved['commands'],1):
                obs=env.step(a)
                np.testing.assert_array_equal(obs['pose'],p[i])
                np.testing.assert_array_equal(obs['q'],q[i])
                np.testing.assert_allclose(obs['tcp'],t[i],atol=1e-10)
        finally:env.close()
        dump(f/'consistency.json',dict(reference_substeps=8592,online_steps=i,online_poses='exact',q='exact',tcp_atol=1.e-10))
        print('ONLINE MATCH',i,flush=True)
    def main():
        if mode=='home':
            from homing13 import run_home
            run_home(out,app)
            return
        if mode in ('construct','console'):
            q0,actions=commands();layout=load(HERE/'layout.json');env=World()
            try:
                obs=env.reset(layout,q0,out/'construction.usdc')
                dump(out/'collision.json',env.engine.physics)
                dump(out/'config.json',dict(params=env.params,layout=layout))
                np.savez_compressed(out/'states.npz',q=q0[None],pose=obs['pose'][None],tcp=obs['tcp'][None])
                export(out);(out/'replay.usdc').rename(out/'initial_visual.usdc')
                if mode=='console':
                    import code
                    code.interact('state = env.step(actions[0])  |  Ctrl+D exits',local=locals())
            finally:env.close()
            return
        f=out/'final' if mode=='loop' else out
        recipe=load(HERE/'recipe.json')
        if mode=='loop':
            iterations=[];recipe=None
            candidates={'direct':None,'measured':None,**load(HERE/'candidates.json')}
            for key,cfg in candidates.items():
                trial=out/key
                solve(trial,key,recipe=cfg)
                result=evaluate(trial)
                iterations.append(dict(name=key,ledger=result['ledger'],accepted=result['accepted'],block_hits=result['block_hits']))
                dump(out/'iterations.json',iterations)
                if result['accepted'] and cfg is not None:
                    recipe=cfg;break
            if recipe is None:raise RuntimeError('No correction passed. Check iterations.json')
        if mode=='custom':
            user_actions=np.load(act,allow_pickle=False)
            if user_actions.ndim!=2 or user_actions.shape[1]!=14 or len(user_actions)==0 or not np.isfinite(user_actions).all():
                raise ValueError('Expected a nonempty finite N x 14 NumPy file.')
            solve(f,'custom',custom=user_actions);export(f)
            return
        solve(f,mode,recipe)
        result=evaluate(f)
        print('AUDIT',result['ledger'],result['accepted'],flush=True)
        if mode in ('physics','test','replay','loop') and not result['accepted']:
            raise RuntimeError('Replay did not pass all conditions. See summary.json')
        if mode in ('loop','test'):online(f)
        if mode=='loop':
            solve(out/'open','open',recipe);evaluate(out/'open')
            dump(out/'intervention.json',intervention(out))
        export(f)
        if mode in ('loop','replay'):
            from render13 import capture
            capture(app,f)
            if mode=='loop':
                for k in ['open','direct','measured','preload']:
                    export(out/k);capture(app,out/k,views=['profile'])
    main()
    print('COVER_OK',mode,flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
