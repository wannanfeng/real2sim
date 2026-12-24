from pathlib import Path
import json,sys
root=Path(__file__).resolve().parents[1]
mode=sys.argv[1];tag=sys.argv[2] if len(sys.argv)>2 else mode
p=root/'logs/queue'/(tag+'.request')
if p.with_suffix('.done').exists():raise FileExistsError(tag)
path=str(Path(sys.argv[3]).resolve()) if len(sys.argv)>3 else '-'
p.with_suffix('.tmp').write_text(json.dumps([mode,str(root/'results'/tag),path]))
p.with_suffix('.tmp').rename(p)
