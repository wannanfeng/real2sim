"""Save trial design before passing only joint edits to a persistent Isaac runtime."""
from pathlib import Path
import sys,json,datetime,subprocess
root=Path(__file__).resolve().parents[1]
def experiment(label,parent,prediction,edits,limit=1740,mode='trial',control=None):
    folder=root/'meta/trials';folder.mkdir(parents=True,exist_ok=True)
    path=folder/(label+'.json')
    if path.exists():raise FileExistsError(label)
    prev={} if parent in ('a02_measured','measured') else json.loads((folder/(parent+'.json')).read_text())
    w={e['id']:e for e in prev.get('edits',[])}
    for key,value in edits.items():
        if value is None:w.pop(key)
        else:w[key]={'id':key,**value}
    data=dict(tag=label,parent=parent,timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),prediction=prediction,limit=limit,edits=list(w.values()),control=control)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    subprocess.run([sys.executable,str(root/'scripts/request.py'),mode,label,str(path)],check=True)
if __name__=='__main__':experiment(*json.loads(sys.argv[1]))
