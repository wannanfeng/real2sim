"""Export review data without CLI transport, thread identifiers, raw media or vendor geometry."""
from pathlib import Path
from argparse import ArgumentParser
from tempfile import TemporaryDirectory
import re
import shutil

from experiments.io import load, sha
from v11.cli import verify
from v11.metric import check
from tools.v11_report import save

ALLOW=(
    'protocol.json','registration.json','priors.json','freeze.json','testing-started.json','summary.json',
    'events.jsonl','coverage/*.json','evidence/*.json','agents/*/geometry-*.json','agents/*/session.json','agents/*/experience.json',
    'agents/*/r?/input.json','agents/*/r?/answer.json','agents/*/r?/accepted.json',
    'agents/*/r?/coverage.json','agents/*/r?/rejected-*.json',
    'runs/*/environment.json','runs/*/measurement.json','runs/*/receipt.json','runs/*/verdict.json',
)


def bundle(root,dest,expect=None):
    root,dest=Path(root).resolve(),Path(dest).resolve()
    check(root!=dest and not dest.exists(),"Use an empty, new location")
    s=verify(root,expect=expect)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tmp=Path(tmp)
        out=tmp/dest.name
        for pattern in ALLOW:
            for p in root.glob(pattern):
                rel=p.relative_to(root)
                check(p.is_file() and p.resolve()==p and not any(x.startswith('.') for x in rel.parts),
                      'Refusing a hidden file or symlink')
                txt=p.read_text()
                check(not re.search(r'(/mnt/|/home/|/tmp/|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}|OPENAI_API_KEY)',txt),
                      'Private host or session information in '+str(rel))
                q=out/rel
                q.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(p,q)
        compact=verify(out,archive=True,expect=s['freeze'])
        check(s==compact,'Summary changed during compact verification')
        save(out,compact)
        hashes=[sha(f)+'  '+str(f.relative_to(out)) for f in sorted(out.rglob('*')) if f.is_file()]
        (out/'SHA256SUMS').write_text('\n'.join(hashes)+'\n')
        out.rename(dest)
    print('WROTE',dest,len(hashes),'files')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--expect')
    a=p.parse_args()
    bundle(a.source,a.destination,a.expect)
