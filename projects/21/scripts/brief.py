from diagnose import *
def brief(k):
    x,R,tcp,gap,qs,bit=analyze(k)
    for f in [155,200,343,519,550,600,630,662,680,700,735,746,753,760,775,800,810,820,830,840,855,880,930,980,1020,1040,1070,1100,1140,1160,1180,1220,1300]:
        if f>=len(x):continue
        i=1 if f<920 else 2
        a=R[f,i,:,2];d=(x[f,i]-x[f,0])@R[f,0]
        print('%4d'%f,'R',x[f,0].round().astype(int),'%.1f'%np.rad2deg(np.arctan2(R[f,0,1,0],R[f,0,0,0])),OBJECTS[i],x[f,i].round().astype(int),'rel',d.round().astype(int),'z',round(a[2],2),'LR',''.join('1'if j>1e-6 else '-'for j in bit[f,i,3:7]))
if __name__=='__main__':brief(sys.argv[1])
