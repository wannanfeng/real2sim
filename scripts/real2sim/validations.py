"""Reference acceptance and intervention checks."""
from common import *
from evaluate import verify,evaluate

def interventions(root):
    def npz(k,name='states'):return dict(np.load(root/k/(name+'.npz')))
    base=npz('final');skip=npz('skip');stiff=npz('stiff')
    idx,col=np.where(base['commands']!=skip['commands'])
    assert min(idx)==117 and max(idx)==159 and set(col)<=set(range(7,13))
    np.testing.assert_array_equal(base['pose'][:118],skip['pose'][:118])
    np.testing.assert_array_equal(base['commands'],stiff['commands'])
    np.testing.assert_array_equal(npz('final','substeps')['pose'][:117*8+1],npz('skip','substeps')['pose'][:117*8+1])
    assert evaluate(root/'skip',False)['sequence']==[1,2,0,2]
    assert evaluate(root/'stiff',False)['sequence']!=[1,1,2,0,2]
    print('INTERVENTIONS OK',flush=True)

def check():
    m=verify(D/'final')
    interventions(D)
    assert m['frames']==400 and m['substeps']==3192
    for tag in ['final','direct','measured','skip','stiff']:
        u=evaluate(D/tag,False)
        rec=load(D/tag/'summary.json')
        assert rec['sequence']==u['sequence'] and rec['ledger_counts']==u['ledger_counts']
        np.testing.assert_allclose(rec['peak_drift_mm'],u['peak_drift_mm'],atol=.002)
    import subprocess
    for f,count in [('compare',310),('final/wide',400),('control',310),('detail',310)]:
        path=D/(f+'.mp4')
        v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(path)]))['streams'][0]
        assert int(v['nb_read_frames'])==count and v['avg_frame_rate']=='30/1'
    print('PRESS CHECK OK | 40 stage-object entries | 3192 substeps | 4 films')
if __name__=='__main__':check()
