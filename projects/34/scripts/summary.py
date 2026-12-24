from pathlib import Path
import json,numpy as np,sys
f=Path('results')/sys.argv[1]
c=json.load(open(f/'cooked.json'))
for k in list(c)[:5]:
    x=np.array(c[k]['vertices_mm'][0]);print(k,len(x),x.min(0).round(3),x.max(0).round(3))
    if k.endswith('hull5'):print(x.round(3))
