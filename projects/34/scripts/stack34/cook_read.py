from geometry import *
def read(folder):
    c=load(folder/'cooked.json')
    for i in range(14):
        name=NAMES[i];arr=[m for path,body in c.items() if f'/D{i:02}/' in path for m in body['vertices_mm']]
        v=np.vstack(arr)
        if i==0:
            print('base',[(len(a),np.min(a,0).round(3),np.max(a,0).round(3))for a in arr])
            print('chamfer',np.array(arr[0]).round(3).tolist()[:28])
        elif i<10:
            r=norm=np.linalg.norm(v[:,:2],axis=1)
            print(name,len(arr),len(v),np.ptp(v,0).round(3),np.percentile(r[r<8],[0,50,100]).round(3))
        else:print(name,len(arr),np.ptp(v,0).round(3))
if __name__=='__main__':read(D/sys.argv[1])
