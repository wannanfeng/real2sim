from pathlib import Path
import json,sys
r=Path(__file__).resolve().parents[1]
mode,tag,name=sys.argv[1:4]
p=r/'logs/queue'/(tag+'.request')
p.with_suffix('.tmp').write_text(json.dumps([mode,str(r/'results'/name),'-']))
p.with_suffix('.tmp').rename(p)
