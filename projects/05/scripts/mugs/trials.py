"""Write one hypothesis + explicit candidate commands to the local PhysX trial queue."""
from common import *
import time
def submit(tag,prediction,jobs,**kw):
    path=ROOT/'trials'/f'{tag}.pending'
    assert not path.exists() and not path.with_suffix('.json').exists()
    tmp=path.with_suffix('.partial')
    dump(tmp,dict(utc=time.strftime('%FT%TZ',time.gmtime()),prediction=prediction,jobs=jobs,**kw))
    tmp.replace(path)
def version(v):
    return load(ROOT/f'outputs/{v}/config.json')['adapter']
