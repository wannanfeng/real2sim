from common import *
from solve import solve
def inspect(d):
    from world import World,omni,PhysicsSchemaTools
    env=World()
    d.mkdir(parents=True,exist_ok=True)
    try:
        env.reset(load(J/'layout.json'),np.load(W/'obs.npz')['q'][0])
        b=env.engine
        cook=omni.physx.get_physx_cooking_interface()
        result={}
        for cid,(i,j,name) in b.lookup.items():
            if '/hull' not in name:continue
            def collect(status,meshes):
                result[name]=dict(status=str(status),vertices_mm=[[[float(x)*1e3 for x in v]for v in m.vertices] for m in meshes])
            cook.request_convex_collision_representation(b.sid.ToLongInt(),cid,False,collect)
        dump(d/'cooked.json',result)
        print('COOKED',len(result),next(iter(result.values()))['status'],flush=True)
    finally:env.close()
def online(d):
    from world import World
    import time
    start=time.monotonic();f=np.load(d/'states.npz');pose=f['pose'];joints=f['q'];a=f['commands']
    env=World()
    try:
        state=env.reset(load(J/'layout.json'),joints[0])
        np.testing.assert_array_equal(pose[0],state['pose'])
        for i,act in enumerate(a):
            state=env.step(act)
            np.testing.assert_array_equal(state['pose'],pose[i+1])
            np.testing.assert_allclose(state['q'],joints[i+1],atol=1e-12,rtol=0)
            if i%300==0:print('ONLINE',i,round(time.monotonic()-start,1),flush=True)
    finally:env.close()
    dump(d/'online.json',dict(poses_identical=True,frames=len(pose),elapsed_s=time.monotonic()-start))
    print('ONLINE MATCH',len(pose),flush=True)

def run(app,m,d,act):
    if m=="online":return online(d)
    if m=='inspect':return inspect(d)
    if m in ('preview','render'):
        from render34 import export,capture
        if not (d/'replay.usdc').exists():export(d)
        return capture(app,d,preview=(m=='preview'))
    if m=='custom':
        u=np.load(act,allow_pickle=False)
        if u.ndim!=2 or u.shape[1]!=14 or not len(u) or not np.isfinite(u).all():
            raise ValueError('custom actions must be finite [N,14] targets.')
        solve(d,m,custom=u,detail=True)
        from render34 import export
        export(d)
        return
    rec=(load(J/'best.json') if m in ('replay','physics','test','open','loop','construct','console') else None) if act=='-' else load(act)
    if m in ('console','construct'):
        from world import World
        from actions import commands
        q0,actions=commands('physics',rec);layout=load(J/'layout.json')
        env=World()
        try:
            state=env.reset(layout,q0,d/'construction.usdc')
            if m=='console':
                import code
                code.interact('obs=env.step(actions[0]) | state=env.reset(layout,q0)',local=locals())
            else:
                from render34 import export
                np.savez_compressed(d/'states.npz',pose=state['pose'][None],q=q0[None],tcp=state['tcp'][None])
                dump(d/'config.json',dict(params=env.params,layout=layout))
                export(d);(d/'replay.usdc').rename(d/'initial_visual.usdc')
        finally:env.close()
        return
    if m=='loop':
        for mode in ('direct','measured','open'):
            run(app,mode,d/mode,'-')
        d=d/'final'
    limit=rec.get('limit') if rec else None
    p,imp=solve(d,m,rec,limit=limit,detail=(m not in ('trial','probe')))
    if m in ('test','loop','physics','replay','measured','direct','open'):
        from evaluate import validate
        report=validate(d)
        if m in ('physics','test','replay','loop'):
            saved=np.load(d/'states.npz')
            np.testing.assert_allclose(saved['commands'],np.load(W/'actions.npy'),rtol=0.,atol=1e-11)
            ref=np.load(D/'final/substeps.npz')
            matched=np.array_equal(ref['pose'],p)
            dump(d/'reference_match.json',dict(identical_substep_poses=matched,expected_seats=4,actual_seats=len(report['seated'])))
            print('REFERENCE MATCH',matched,flush=True)
            if m=='test':assert matched
    if m in ('loop','test'):online(d)
    if m in ('loop','replay'):
        from render34 import export,capture
        export(d);capture(app,d)
