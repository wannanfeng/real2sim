"""Independently decode the raw recordings and check every evidence value again."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from argparse import ArgumentParser
from experiments.io import load, sha
from v10.evidence import sensors, verify
from v10.metric import check
from v10.worker import adapter


def recheck(root,lanes):
    plan=load(root/'protocol.json')
    def one(key):
        ep=int(key)
        case=adapter(plan["task"]).case(ep)
        source=sensors.extract(case)
        source["extractor_sha256"]=sha(Path(sensors.__file__))
        p=root/'evidence'/f'{ep}.json'
        checks=verify(case,source)
        check(source==load(p) and sha(p)==plan["evidence"][key]["sha256"],'Decoded evidence differs for '+key)
        check(checks==load(root/'coverage'/p.name),'Coverage mismatch for '+key)
        print('SOURCE VERIFIED',plan['task'],ep,checks['windows'],checks['available'],flush=True)
        return checks['available']
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        return sum(pool.map(one,plan["evidence"]))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('study',nargs='+',type=Path)
    p.add_argument('--lanes',type=int,default=1)
    a=p.parse_args()
    print('VERIFIED CELLS',sum(recheck(d,a.lanes) for d in a.study))
