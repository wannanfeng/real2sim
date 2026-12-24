"""Offline integrity checks and distinct, predeclared physics findings for #390."""
from evaluate import *
from actions import commands
from geometry import collider
def check():
    assert sha(SDK)=='99c0a1e212579daa097697104904c58ad17cc158e5f1eb1dba379c6dd8e7387f'
    for line in (ROOT/'logs/frozen.sha256').read_text().splitlines():
        digest,path=line.split(None,1);assert sha(ROOT/path)==digest,path
    manifest=ROOT/'manifest.json'
    if manifest.exists():
        for key,digest in load(manifest)['sha256'].items():
            if not (ROOT/key).is_file() or sha(ROOT/key)!=digest:raise ValueError('File changed or missing '+key)
    r=load(W/'episode.json')
    assert r['episode_index']==390 and r['task_family']=='ROBODOJO-REAL-34' and r['length']==1741
    timed=np.load(W/'obs.npz')
    np.testing.assert_allclose(timed['t'],np.arange(1741)/30,rtol=0.,atol=2.e-6)
    assert np.isfinite(timed['q']).all() and np.isfinite(timed['a']).all()
    for tag in ('direct','measured','final','open'):
        f=D/tag;x=np.load(f/'states.npz');s=np.load(f/'substeps.npz');p=s['pose'];is_full=s['contact_valid'][1:].all() if 'contact_valid' in s.files else (tag in ('direct','measured') and np.load(f/'contact.npz')['points'].shape[0]>0)
        assert p.shape==(13921,14,7) and x['commands'].shape==(1740,14) and is_full
        assert np.isfinite(p).all() and np.array_equal(p[::8],x['pose'])
        np.testing.assert_allclose(s['t'],np.arange(len(p))/240,atol=1.e-12)
        np.testing.assert_allclose(x['commands'],commands(tag)[1],rtol=0.,atol=1.e-11)
        c=load(f/'config.json');assert c['params']==load(J/'world.json') and c['layout']==load(J/'layout.json')
        np.testing.assert_allclose(np.load(f/'body.npz')['mass'].ravel()[:10],c['params']['masses_kg'],rtol=2.e-6)
        z=metrics(p)
        seated=[NAMES[i] for i in range(6,10) if z[i]['seated'][-1]]
        retained=[NAMES[i] for i in range(1,6) if z[i]['inserted'].all()]
        m=load(f/'metrics.json');assert seated==m['seated'] and retained==m['retained']
        with (f/'objects.csv').open(encoding='utf-8-sig')as file:ledger=audit(csv.DictReader(file),evidence())
        assert len(ledger)==130 and collections.Counter(row['verdict']for row in ledger)==m['ledger_counts']
        print(tag,'seated',len(seated),'/4, starters retained',len(retained),'/5, ledger',m['ledger_counts'])
        if tag=='final':
            assert len(seated)==4 and len(retained)==5
            for i,f1,f2 in SEATS:assert z[i]['seated'][f2*8:].all()
            assert not any(z[j]['wrong_peg'].any()for j in range(6,10))
            for j,row in enumerate(action_cost(x)):
                assert row['position_mm']['value']<=15.00001 and row['z_mm']['value']<=10.00001 and row['target_gap_mm']['value']<=7 and row['angle_deg']['value']<1e-6 and row['joint_limits_ok']
                mask=np.zeros(1740,bool)
                for a,b in [[(409,959),(1431,1705)],[(105,309),(320,778),(968,1429)]][j]:mask[a-1:b]=True
                cols=slice(j*7,j*7+7)
                np.testing.assert_array_equal(x['commands'][~mask,cols],timed['q'][1:][~mask,cols])
            assert load(f/'online.json')['poses_identical']
            print('Declared visual and event deviations retained',m['failures'])
    a,b=[np.load(D/tag/'substeps.npz')for tag in ('final','open')]
    for k in ('pose','vel','imp'):np.testing.assert_array_equal(a[k][:1491*8+1],b[k][:1491*8+1])
    assert 'blue'not in load(D/'open/metrics.json')['seated']
    assert len(load(D/'d00_cooking/cooked.json'))==198
    print('STACK34_CHECK_OK 1741 frames, 13921 states, intervention prefix through f1491. Integrity checks do not waive deviations.')
if __name__=='__main__':check()
