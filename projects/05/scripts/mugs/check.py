"""Offline structural, negative-control, motion-bound and task checks."""
from common import *
from evaluate import analyse,comparison
from evidence import evidence
from adapt import commands
import sys,subprocess
OUT=ROOT/'outputs'
def verify(folder=OUT/'final',full=False):
    from compare_review import summary
    assert load(J/'evidence.json')==evidence()
    assert sha(ROOT/'REVIEW_CRITERIA.md')==(ROOT/'logs/review.sha256').read_text().split()[0]
    for key in ('world.json','layout.json'):
        assert sha(J/key)==sha(ROOT/'prior'/key)
    measures=summary(folder,write=False)
    assert not measures['prior']['rack_pass'] and not measures['prior']['swing_pass']
    print('REVIEW',measures['review']['turn_deg'],measures['review']['recovery_deg'],measures['review']['peaks'],measures['review']['span_px'])
    assert measures['review']['rack_pass'] and measures['review']['swing_pass']
    assert load(D/'episode.json')['episode_index']==99
    assert sha(ROOT/'ACCEPTANCE.md')==(ROOT/'logs/preregister.sha256').read_text().split()[0]
    if (D/'manifest.json').exists():
        for k,v in load(D/'manifest.json').items():assert sha(ROOT/k)==v,k
    z=np.load(folder/'states.npz');ss=np.load(folder/'substeps.npz')
    assert z['pose'].shape==(1014,7,7) and ss['pose'].shape==(16209,7,7)
    assert np.allclose(np.linalg.norm(ss['pose'][:,:,3:],axis=2),1.,atol=1.e-5)
    q0,cmd=commands('replay',load(J/'demo.json'))
    # SciPy 1.11 Debian vs RoboLab differ by ~5e-15 rad in the IK solve.
    np.testing.assert_allclose(z['commands'][:983],cmd,rtol=0.,atol=1e-11)
    cmd=z['commands'][:983]
    assert np.all(z['commands'][983:]==cmd[-1])
    geo=load(folder/'geometry.json')
    assert geo['parts']==222 and np.allclose(np.ravel(geo['mass']),[.203,.046,.046,.034,.034,.034,.034])
    m=analyse(folder,output=False)
    assert m['grid']==dict(checked=36,mismatch=0,unknown=0)
    assert all(m['stable_assigned'])and not m['handle_penetration_alerts']
    delta=cmd-np.load(D/'obs.npz')['q'][1:];rows=np.arange(len(delta))
    for j,a in enumerate(m['vs_measured']):
        assert a['tcp_mm']['max']<=[16.,20.][j]+1.e-5 and a['orientation_deg']['max']<.2
        assert a['target_gap_delta_mm']['max']<=[3.,7.5][j]+1.e-5
        mask=(rows>=374)&(rows<=619)if j==0 else ((rows>=79)&(rows<=264))|((rows>=639)&(rows<=962))
        assert (delta[~mask,7*j:7*j+7]==0).all()
        print('TCP',j,round(a['tcp_mm']['max'],4),'mm',round(a['orientation_deg']['max'],5),'deg')
    if full:
        ref=np.load(OUT/load(J/'chosen.json')['trial']/'substeps.npz')
        old=np.load(ROOT/'prior/final/substeps.npz')
        for key in ['pose','vel','imp']:
            assert np.array_equal(old[key][:528*16+1],ss[key][:528*16+1])
        old_u=np.load(ROOT/'prior/final/states.npz')['commands']
        changed=old_u[:983]!=cmd
        assert not changed[:,6:].any() and not changed[:528].any() and not changed[611:].any()
        for key in ['pose','vel','imp']:assert np.array_equal(ref[key],ss[key][:len(ref[key])]),key
        for name,expected in [('direct',[False,False]),('measured',[False,False]),('hold',[True,False]),('open',[False,False])]:
            result=analyse(OUT/name,output=False)
            assert result['stable_assigned']==expected and result['grid']['mismatch']>0
            if name in ('hold','open'):
                shift={'hold':665,'open':99}[name]
                n=shift*16+1
                other=np.load(OUT/name/'substeps.npz')
                for key in ['pose','vel','imp']:assert np.array_equal(ss[key][:n],other[key][:n])
                u=np.load(OUT/name/'states.npz')['commands']
                np.testing.assert_allclose(u,commands(name,load(J/'demo.json'))[1],rtol=0.,atol=1e-11)
                assert np.flatnonzero((cmd!=u).any(1))[0]==shift
        for kind in ['direct','measured']:
            u=np.load(OUT/kind/'states.npz')['commands']
            assert np.array_equal(u,commands(kind)[1])
        assert load(OUT/'online.json')==dict(samples=1014,max_abs_component_mm=0.,max_abs_quat=0.,max_abs_impulse_Ns=0.)
        assert load(folder/'config.json')['params']==load(J/'world.json')
        assert load(folder/'config.json')['layout']==load(J/'layout.json')
        assert not measures['review']['touch_again']
        assert len(measures['review']['prominent_peaks'])>=3
        assert load(OUT/'pink_review.json')['outputs/final']['last_detectable_speed_frame']<955
        disk=load(OUT/'disk.json')
        print('Wrist displacement px (real, old, new)',disk['observed_px']['net'],disk['old']['wrist_px']['net'],disk['new']['wrist_px']['net'])
        for key in ('direct','measured'):
            other=np.load(OUT/key/'substeps.npz')
            original=np.load(ROOT/'prior'/key/'substeps.npz')
            for field in ('pose','vel','imp','points'):assert np.array_equal(other[field],original[field])
    for name in ['wide','top','wrist','profile','arms','close']:
        video=folder/(name+'.mp4')
        if full:assert video.exists(),video
        if video.exists():
            record=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(video)])
            meta=json.loads(record)['streams'][0]
            assert int(meta['nb_frames'])==(260 if name=='close' else 984) and meta['r_frame_rate']=='30/1'
    print('TASK05_CHECK_OK | 36/36 scoped checks | white on 1, pink on 5 | no external scorer')
if __name__=='__main__':verify(Path(sys.argv[1])if len(sys.argv)>1 else OUT/'final',full=len(sys.argv)==1)
