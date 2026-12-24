"""Bundle the comparison films and the stage-by-object audit for offline use."""
from base20 import *
import base64,csv
def page(root=D):
    final=root/'final'
    compare=(root/'compare.mp4') if (root/'compare.mp4').exists() else final/'compare.mp4'
    def clip(name):return (root/(name+'.mp4')) if (root/(name+'.mp4')).exists() else final/(name+'.mp4')
    audits={}
    for tag in ['raw','state','grip','push','pass','final','soft','stiff','skip','open','turn_test','withdraw','flat','bad_command','move_only','no_leaf','seal0']:
        path=root/tag
        if not path.exists():continue
        rows=[]
        with (path/'stages.csv').open(encoding='utf-8-sig')as file:
            for r in csv.DictReader(file):
                rows.append(dict(bad=r['verdict']=='mismatch',real=int(r['real_anchors']),first=r['first_mismatch'],
                                 checks=json.loads(r['details']),xy0=[r['x_mm_entry'],r['y_mm_entry']],xy1=[r['x_mm_exit'],r['y_mm_exit']],
                                 tilt=r['tilt_deg_max'],lift=r['z_mm_max']))
        audits[tag]=dict(rows=rows,summary=load(path/'summary.json'))
    data=dict(stages=load(final/'evidence.json')['stages'],audits=audits,revision=load(root/'revision.json'))
    source=(HERE/'review.html.in').read_text(encoding='utf8')
    head,tail=source.replace('EMBED_AUDITS',json.dumps(data,ensure_ascii=False,separators=(',',':'))).split('EMBED_MEDIA')
    with (root/'review.html').open('w',encoding='utf8')as out:
        out.write(head+'{')
        for i,(k,f)in enumerate([('twist',clip('twist')),('turn',clip('turn')),('compare',compare),('cable',root/'cable.mp4'),('controls',root/'controls.mp4'),('probe',root/'intervention.mp4'),('home',root/'home/return.mp4')]):
            out.write((','if i else '')+k+':"'+base64.b64encode(f.read_bytes()).decode()+'"')
        out.write('}'+tail)
    print('REVIEW',root/'review.html',flush=True)
if __name__=='__main__':page(Path(sys.argv[1]) if len(sys.argv)>1 else D)
