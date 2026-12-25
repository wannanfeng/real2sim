"""Create a source-only archive. No recursive inclusion of past experiment directories."""
from pathlib import Path
from hashlib import sha256
import sys,zipfile
from ar2s.source import vendor,VENDOR,PKG

ROOT=PKG.parent
RELEASE_FILES=[
    'README.md','RESULTS.md','EVALUATION.md','pipeline.py','package.py','skill/SKILL.md',
    'tests/test_public.py','tests/test_study.py','tests/test_evaluation.py',
    'tests/test_mugs.py','tests/test_sorting.py','ar2s/robot-source.json',
    'ar2s/dataset.json','ar2s/analogues.json','ar2s/identified.json','ar2s/previous.json',
    'ar2s/raster.cpp','ar2s/review.html','recipes/05-99.json','recipes/39-487.json',
    'recipes/17-shared.json','recipes/loaded-05-99.json','recipes/loaded-39-487.json']
MODULES=('__init__ calibrate diagnostics registration robot scene session session_tools solve source '
         'station worker yam eval_data eval_goals eval_process evaluation geometry identify_loss '
         'integrity media mugs playback register_press review sorting study press_review')


def package(dest):
    origin=vendor()
    paths=[ROOT/f for f in RELEASE_FILES]+[PKG/(name+'.py') for name in MODULES.split()]
    paths.extend(VENDOR/path for path in origin['files'])
    checks={}
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as output:
        for p in paths:
            name=p.relative_to(ROOT).as_posix()
            if p.is_symlink() or not p.resolve().is_relative_to(ROOT):
                raise ValueError('Invalid source path')
            data=p.read_bytes()
            if p.suffix=='.py' and any(k in data.lower() for k in
               [b'/' + b'mnt/',b'from v' + b'18 ',b'.' + b'whl',b'rests.' + b'json.gz',b'google' + b'drive']):
                raise ValueError('Unexpected external dependency in '+name)
            checks[name]=sha256(data).hexdigest()
            output.writestr(name,data)
        output.writestr('SHA256SUMS',''.join(value+'  '+key+'\n' for key,value in sorted(checks.items())))
    with zipfile.ZipFile(dest) as output:
        if output.testzip() or any(sha256(output.read(k)).hexdigest()!=h for k,h in checks.items()):
            raise ValueError('Archive integrity failure')
    print(len(checks),'verified files')


if __name__=='__main__':
    package(Path(sys.argv[1]))
