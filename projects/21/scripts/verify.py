"""Fast, offline integrity check. Always report physical failures separately."""
from diffs import *
import hashlib,subprocess,sys
def verify(d):
    check=d==D
    data=load(W/'episode.json')
    assert data['length']==1311 and data['task_family']=='ROBODOJO-REAL-21' and data['episode_index']==277
    ref=load(ROOT/'research/sources.json')
    for name,expected in ref['files'].items():
        with open(ROOT/name,'rb')as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('source changed: '+name)
    with zipfile.ZipFile(SDK)as wheel:
        for k,val in ref['wheel_members'].items():assert hashlib.sha256(wheel.read(k)).hexdigest()==val
    same(d/'final',D/'repeat')
    if check:same(D/'final',D/'online')
    z=np.load(W/'obs.npz')
    base=d/'baseline' if check else d
    q=np.load(base/'measured/states.npz')['q'];np.testing.assert_array_equal(q,z['q'])
    np.testing.assert_array_equal(np.load(base/'direct/states.npz')['commands'],z['a'][:-1])
    from motion import commands
    np.testing.assert_allclose(commands()[1],np.load(d/'final/states.npz')['commands'],rtol=0,atol=1e-12)
    f=d/'final'
    control=delta(f,base/'measured')
    assert control['arm_outside_budget']==0 and max(r['mm_or_deg']for r in control['angle_deg'])<.01
    assert [6,13]==sorted(set(range(14))-set(control['columns']))
    c=comparison(f,d/'open')
    assert c['standard']['right_dual_steps']>0 and c['open']['right_dual_steps']==0
    if check:
        assert load(D/'online/online.json')['steps']==1310
        for name in ['compare','detail','wrist','wide','top','profile']:
            stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(f/(name+'.mp4'))]))['streams'][0]
            assert int(stream['nb_frames'])==1311 and stream['r_frame_rate']=='30/1'
        assert load(D/'a3/summary.json')['object_cells']['mismatch']>0
        assert load(D/'b2/summary.json')['object_cells']['mismatch']>0
        assert max(t['depth']for t in load(D/'fine/sensitivity.json')['end'].values())>40
    if not check:dump(d/'intervention.json',c)
    report=load(f/'summary.json')
    s=np.load(f/'substeps.npz');p=s['pose']
    assert len(p)==10481 and np.isfinite(p).all()
    for i in (1,2):
        result=rel(p,i)
        row=report['final'][i-1]
        assert int(result['well'][-1])==row['well'] and abs(result['depth'][-1]-row['depth_mm'])<.0001
    assert report['estimated_progress']==100 and report['steps']==10480
    print('Integrity OK | pinned SDK + I2RT + episode | exact state, velocity and contact replay | alternative action verified')
    print('Task estimate',report['estimated_progress'],'/ 100 | stage-object cells',report['object_cells'])
    print('Strict physical audit:', 'PASS'if report['strict_pass']else 'FAIL','| worst reported separation mm',report['minimum_contact_mm'])
if __name__=='__main__':verify(Path(sys.argv[1]) if len(sys.argv)>1 else D)
