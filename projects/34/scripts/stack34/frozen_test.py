from common import *
def compare(f):
    r=D/'final'
    result={}
    for file,keys in [('states.npz',['q','commands','tcp','pose']),('substeps.npz',['pose','vel','imp','t'])]:
        a=np.load(r/file);b=np.load(f/file)
        result[file]={key:bool(np.array_equal(a[key],b[key])) for key in keys}
    assert all(all(x.values())for x in result.values())
    dump(META/'fresh_process.json',dict(run=f.name,matching=result))
if __name__=='__main__':compare(Path(sys.argv[1]))
