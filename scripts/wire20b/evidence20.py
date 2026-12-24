"""Review landmarks labelled in original RGB. No read of replay poses."""
from base20 import *
from PIL import Image,ImageDraw
from scipy.interpolate import CubicSpline
EXTRA={
190:[[263,204],[274,200],[285,201.5],[295,210],[300,226],[302,244],[300,263],[294,279],[284,289],[270,294],[256,293],[244,285],[233,274]],
201:[[273,220],[286,218],[297,221],[306,230],[312,244],[314,263],[310,283],[302,298],[293,308],[282,314],[268,314],[257,310],[248,301],[241,289]],
210:[[289,242],[302,241],[312,246],[318,257],[321,273],[319,291],[313,310],[302,327],[289,337],[275,341],[262,340],[251,334],[244,324],[239,310]],
346:[[324,254],[335,257],[342,264],[347,277],[347,290],[342,307],[332,323],[318,337],[301,347],[284,349],[268,342],[257,330],[250,317],[248,303]],
595:[[347,248],[355,254],[360,264],[362,277],[361,290],[355,305],[344,319],[332,331],[317,341],[302,347],[288,349],[274,344],[264,334],[258,321],[257,310],[258,300]]}
TIP={190:[[233,274],[227,264]],201:[[241,289],[236,277]],210:[[239,310],[236,296]],346:[[248,303],[249,291]],595:[[258,300],[259,286]]}
def measure():
    ref=load(D/'anchors.json');E=ref['camera']
    for n,poly in EXTRA.items():
        a=world(poly,4,E);a[:3]=world(poly[:3],[15,10,6],E)
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
        ref['wire'][str(n)]=CubicSpline(d,a,axis=0)(np.linspace(0,d[-1],101))
        ref['wire_uv'][str(n)]=poly
        ref['terminal_uv'][str(n)]=TIP[n]
        ref['terminal'][str(n)]=world(TIP[n],12,E)[1,:2]
    ref['label']='The first terminal is occluded in frame 0. Point marked on stationary frame 149 before contact. Intermediate curves are for residual reporting, not control.'
    z=np.load(W/'obs.npz');q=z['q'];assert q.shape==(694,14) and np.max(abs(z['t']-np.arange(694)/30))<2e-6
    raw=np.load(W/'raw.npz')
    ref['timing']=dict(max_drift_s=np.max(abs(z['t']-np.arange(694)/30)),raw_counts=[len(raw[s+'_timestamp']) for s in ['left','right']],max_interval_ms=[np.diff(raw[s+'_timestamp']).max()*1e3 for s in ['left','right']])
    ref['grip']=dict(right_plateau_mm=float(93.9*np.median(q[280:470,13])),left_plateau_mm=float(93.9*np.median(q[470:650,6])))
    ref['annotations']=[
        [0,'Top RGB, right wrist #188 and #235','Adapter lies on its broad face. Prongs point to the near edge.'],
        [149,'Top RGB','Plug free before the first push.'],
        [190,'Top RGB','First push toward viewer. Clockwise return after initial positive yaw excursion.'],
        [252,'Top RGB and left wrist','Cable near desk edge. Right jaw partly closes then reopens.'],
        [279,'Right wrist and follower','Right fingers close across broad dimension.'],
        [346,'Top RGB','Second push rotates switch end toward viewer.'],
        [415,'Top RGB','Cord changes shape and terminal orientation.'],
        [470,'Both wrists and apertures','Simultaneous grip of opposite faces.'],
        [490,'Right wrist','Right fingers apart. Left carries the adapter.'],
        [520,'Left wrist','Adapter points down. Six socket faces visible.'],
        [560,'Left wrist','Approach target area. Prongs partly hidden.'],
        [595,'Top RGB switch, left wrist','Strip slides away during press. Blade depth unknown.'],
        [660,'Left wrist','Left fingers opening.'],
        [693,'Left wrist','Released adapter upright on third visible position from switch. Exact gap and insertion depth hidden.']]
    dump(D/'real.json',ref)
    top=np.load(W/'topdown_left.npy',mmap_mode='r')
    canvas=Image.new('RGB',(1380,1152))
    for k,n in enumerate([0,190,201,210,252,346,415,595,693]):
        frame=149 if n==0 else n
        im=Image.fromarray(top[frame,158:350,145:375]).resize((460,384));g=ImageDraw.Draw(im)
        def pts(p):return [tuple(x)for x in ((np.asarray(p)-[145,158])*2+1)]
        g.line(pts(ref['wire_uv'][str(n)]),fill='#05e5b7',width=2);g.line(pts(ref['terminal_uv'][str(n)]),fill='#ec8748',width=3)
        if str(n) in ref['ends']:g.line(pts(ref['ends'][str(n)]),fill='#d55aac',width=2)
        g.text((8,8),'F '+str(frame),fill='white',stroke_width=1,stroke_fill='black')
        canvas.paste(im,(460*(k%3),384*(k//3)))
    canvas.save(D/'landmarks.jpg',quality=96)
if __name__=='__main__':measure()
