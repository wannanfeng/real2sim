"""One local edit in the external left wrist adapter. Angular profiles in degrees."""
from base20 import *
from guidance import trace
from scipy.interpolate import PchipInterpolator
from arm21 import basis,YAW21
from motion20 import commands
def revise(turns=None,shift=None,extra_z=None):
    old=load(HERE/'previous.json');knots=old['ik']['0'][2]
    flat=trace([547.6,258.7],-31.1,[(583,0,0),(599,24,28),(620,24,28),(650,12,23),(664,12,23)])
    rot=basis(-YAW21[0])
    def by_frame(points):
        a=np.array(points)
        return PchipInterpolator(a[:,0],a[:,1:],axis=0)
    if turns:fn=by_frame(turns)
    if shift:xy=by_frame(shift)
    if extra_z:z=by_frame(extra_z)
    for i,(k,row) in enumerate(zip(knots,flat)):
        n=k[0]
        if n<578:continue
        k[4:]=row[4:]
        if turns and turns[0][0]<=n<=turns[-1][0]:
            vr=Rot.from_euler('z',float(fn(n)[0]),degrees=True)*Rot.from_rotvec(np.radians(k[4:]))
            k[4:]=np.degrees(vr.as_rotvec()).tolist()
        if shift and shift[0][0]<=n<=shift[-1][0]:
            k[1:3]=(np.array(k[1:3])+rot[:2,:2]@xy(n)).tolist()
        if extra_z and extra_z[0][0]<=n<=extra_z[-1][0]:k[3]+=float(z(n)[0])
    return old
def test(tag,params=None,rec=None):
    from simulate20 import solve
    return solve(D/tag,recipe=revise() if rec is None else rec,params=params or load(D/'old/world.json'))
if __name__=='__main__':
    a=commands(recipe=revise())[1];old=np.load(D/'old/states.npz')['commands']
    idx=np.where(np.max(abs(a-old),axis=1)>1e-9)[0]
    print('changes',idx.min(),idx.max(),np.max(np.abs(a-old),axis=0))
def seat(delay=8,lead=0,press=0,offset=(0,0),angle=None,moves=None,tail=0):
    # Push the strip after the shell has reached the deck. Lift away only after gripper release.
    r=revise(turns=angle);knots=r['ik']['0'][2]
    old=np.array([[583,0,0],[599,24,28],[620,24,28],[650,12,23],[664,12,23]])
    new=np.asarray(moves or [[583+delay,0,0],[599+delay,24,28],[620,24,28],[650,12,23],[664,12,23]])
    fo=PchipInterpolator(old[:,0],old[:,1:],axis=0)
    fn=PchipInterpolator(new[:,0],new[:,1:],axis=0)
    turn=basis(-YAW21[0]);axis=basis(np.deg2rad(-31.1))
    pres=PchipInterpolator([570,584,591,620,634,648,657,662,664],[0,-lead*.45,-lead-press,-press,-press,-press,-press,-tail,0])
    for k in knots:
        n=k[0]
        if not 570<=n<=664:continue
        delta=fn(max(n,new[0,0]))-fo(max(n,583))
        w=np.clip(min((n-570)/8,(664-n)/5),0.,1.)
        k[1:4]=(np.array(k[1:4])+turn@(np.r_[delta,pres(n)]+w*(axis@np.r_[offset,0.]))).tolist()
    return r

def advance(land=582,start=583,end=599,span=(24,28),press=.65,begin=570,ease=False):
    # Move the last 13 mm of the descent earlier, keeping the original lateral gesture.
    # Measured follower reaches its low plateau around frame 584; preserve all upstream knots.
    moves=[[start,0,0],[end,*span],[620,*span],[650,12,23],[664,12,23]]
    if ease:moves.insert(0,[start-2,0,0])
    r=seat(delay=0,press=press,moves=moves)
    profile=np.array([[518,125],[532,96],[544,74],[553,70.2],[562,68.8],[570,65.6],[581,60.0],[591,52.75],[620,52.75],[634,53.4],[651,53.4],[659,53.7],[664,70.]])
    ref=PchipInterpolator(*profile.T)
    pre=PchipInterpolator([570,584,591,620],[0,0,-press,-press])
    from scipy.interpolate import CubicHermiteSpline
    fn=CubicHermiteSpline([begin,land],[ref(begin)+pre(begin),52.75-press],[ref(begin,1)+pre(begin,1),0])
    for k in r['ik']['0'][2]:
        n=k[0]
        if begin<n<591:
            k[3]+=float(fn(n)if n<land else 52.75-press)-float(ref(n)+pre(n))
    return r
