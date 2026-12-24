from common import *
def quick(folder,detail=''):
    f=D/folder
    r=np.load(f/'states.npz');s=np.load(f/'substeps.npz')
    p=s['pose'];imp=s['imp'];u=r['q'];h=(len(p)-1)//(len(u)-1)
    def index(f):return int(f*h)
    def view(j,frames):
        frames=[k for k in frames if index(k)<len(p)]
        x=p[np.array(frames,int)*h,j];R=rotation(x)
        for n,q,m in zip(frames,x,R):
            n2=index(n)
            a=imp[max(0,n2-h+1):n2+1,j].sum(0)
            names=NAMES+['table','shell']
            pairs=' '.join(names[k] for k in np.flatnonzero(a>1.e-6))
            if j<10:
                s=1 if j in [0,6,8] else 0
                fpair=p[n2,10+2*s:12+2*s,:3]*1000
                grip=np.linalg.norm(fpair[0]-fpair[1])-5.34
                tcp=r['tcp'][n,s,:3,3]*1000
                print('%d'%n,*np.round(q[:3]*1000,1),round(yaw(m),2),round(np.degrees(np.arccos(np.clip(m[2,2],-1,1))),2),f'g{grip:.1f}', 'Δtcp',np.round(q[:3]*1000-tcp,1),pairs)
    print(folder,'frames',len(u))
    for j in [0,6,7,8,9]:
        a=imp[:,j,10:14];which=np.flatnonzero(a.max(1)>1.e-7)
        end=p[-1,j,:3]*1000
        print(j,'zmax',round(p[:,j,2].max()*1e3,1),'end',end.round(1),'finger spans',[(round(seg[0]/h,1),round(seg[-1]/h,1))for seg in np.split(which,np.flatnonzero(np.diff(which)>5*h)+1)if len(seg)])
    if not detail:return
    if ':' in detail:
        j,begin,end,step=map(int,detail.split(':'));view(j,range(begin,end+1,step));return
    if 'b'in detail:view(0,[0,120,150,170,176,180,182,184,186,190,195,202,210,218,228,240,250,259,270,275,285,300,350,450,580,650,750,960,1175,1425,1740])
if __name__=='__main__':
    quick(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '')
