from common import *
import csv,base64
def page():
    data=dict(stages=load(D/'final/evidence.json')['stages'])
    for name in ['final','direct','measured','skip','stiff']:
        f=D/name
        u=np.load(f/'substeps.npz')
        p=u['pose'][::8,[0,1,2,10,11],:3]
        with (f/'stages.csv').open(encoding='utf-8-sig')as fp:
            ledger=[dict(target=r['role']=='target',tests=json.loads(r['details']),bad=r['verdict']=='mismatch') for r in csv.DictReader(fp)]
        data[name]=dict(ledger=ledger,x=u['stroke'][::8].round(4).tolist(),events=load(f/'switches.json')['events'],
            dist=(np.linalg.norm(p-p[:1],axis=2)*1000).round(4).tolist(),pulses=load(f/'summary.json')['sim_pulses'])
    a,b=(J/'review.html.in').read_text().replace('EMBED_DATA',json.dumps(data,ensure_ascii=False,separators=(',',':'))).split('EMBED_VIDEOS')
    with (D/'review.html').open('w')as out:
        out.write(a+'{')
        for i,k in enumerate(['compare','detail','control','wide']):
            path=(D/'final' if k=='wide' else D)/(k+'.mp4')
            out.write((','if i else '')+k+':"'+base64.b64encode(path.read_bytes()).decode()+'"')
        out.write('}'+b)
if __name__=='__main__':page()
