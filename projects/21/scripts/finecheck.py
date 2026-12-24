"""Separate 480 Hz sensitivity run. It does not replace the 240 Hz frozen evaluation."""
from metrics import *
def inspect(folder):
    s=np.load(folder/'substeps.npz');p=s['pose'];c=s['contacts']
    assert len(p)==20961
    x=np.load(folder/'states.npz')
    u=np.load(D/'final/states.npz')
    np.testing.assert_array_equal(x['commands'],u['commands'])
    np.testing.assert_array_equal(x['q'],u['q'])
    d={}
    for i in (1,2,5,6):
        a=c[((c[:,1]==0)&(c[:,2]==i))|((c[:,1]==i)&(c[:,2]==0))]
        d[NAMES[i]]=dict(peak_negative_mm=-a[:,-1].min()*1000.,frame=a[a[:,-1].argmin(),0]/16)if len(a)else None
    result={}
    for i in (1,2):
        a=rel(p,i)
        result[OBJECTS[i]]={k:v[-1]for k,v in a.items()if k in ('tilt','depth','seated','well','axis_offset','upright')}
    obj=dict(hz=480,steps=len(p)-1,contact_rack=d,end=result,rack_mm=p[-1,0,:3]*1000.,position_error_mm=np.linalg.norm(p[-1,0,:2]*1000.-[567,240]),max_tip_change_mm=np.linalg.norm(x['pose'][:,:3,:3]-u['pose'][:,:3,:3],axis=2).max(0)*1000)
    dump(folder/'sensitivity.json',obj)
    print(obj)
if __name__=='__main__':inspect(Path(sys.argv[1])if len(sys.argv)>1 else D/'fine')
