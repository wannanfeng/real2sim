"""Build the pinned RoboDojo shard list and invoke the project's read-through cache."""
from pathlib import Path
import os,sys,json,subprocess
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
H=Path(os.environ.get('ROBO_HF',Path.home()/'.cache/auto-real2sim/real-robodojo-teleop-500'))
revision=json.loads((H/'.local/repo.json').read_text())['sha']
assert revision=='648c6ea4ef64a3434be402fd9b149199053c3270'
episode=pq.read_table(H/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','=',238)]).to_pylist()[0]
assert episode['task_family']=='ROBODOJO-REAL-20'
files=['raw/episode_000238.parquet']
for side in ['topdown','wrist_left','wrist_right']:
    for typ in ['left','depth']:
        key='videos/observation.images.'+side+'_'+typ
        files.append(key+'/chunk-%03d/file-%03d.mp4'%(episode[key+'/chunk_index'],episode[key+'/file_index']))
records=[r for r in json.loads((H/'.local/tree.json').read_text()) if r['path'] in files]
assert len(records)==7
print([(r['path'],r['size']) for r in records],flush=True)
(H/'.local/files_wire20b_238.json').write_text(json.dumps(records,indent=2))
subprocess.run([sys.executable,'-u',str(ROOT/'scripts/real2sim/download.py'),'wire20b','238'],check=True)
subprocess.run([sys.executable,'-u',str(ROOT/'scripts/real2sim/prepare.py'),str(ROOT/'outputs/wire20b_238/work'),'20','238'],check=True)
