"""Build a local, self-contained review index for solved trials and adjacent movies."""
from pathlib import Path
import json
import argparse
from .source import load,PKG
from .study import review


def entry(root,film):
    if not Path(film).is_file():
        raise FileNotFoundError(film)
    result=review(root)
    run=root/'trials'/result['selected']
    v=load(run/'verdict.json')
    proof=load(run/'integrity.json')
    return dict(report=v,proof=proof,media=Path(film).name,mode=load(root/'inputs.json')['mode'],
                instruction=load(root/'evidence/episode.json')['instruction'])


def create(dest,pairs):
    data=[entry(root,film) for root,film in pairs]
    if not data:
        raise ValueError('No studies')
    html=(PKG/'review.html').read_text()
    dest.write_text(html.replace('__DATA__',json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--pair',nargs=2,type=Path,action='append',required=True,metavar=('STUDY','MOVIE'))
    a=p.parse_args()
    create(a.dest,a.pair)
