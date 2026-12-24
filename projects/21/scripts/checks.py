from tubes import *
def same(folder,ref,prefix=None):
    count={}
    for key,fields in {'states':['q','commands','pose','tcp'],'substeps':['pose','imp','velocity']}.items():
        a,b=[np.load(p/(key+'.npz'))for p in (folder,ref)]
        for field in fields:
            x,y=a[field],b[field]
            if prefix is not None:
                n=prefix+(field!='commands') if key=='states' else prefix*SUB+1;x=x[:n];y=y[:n]
            if not np.array_equal(x,y):raise AssertionError((field,x.shape,y.shape,np.max(abs(x-y))))
            count[key+'.'+field]=len(x)
    return count
def validate_online(f):
    from environment import World
    z=np.load(f/'states.npz');c=load(f/'config.json');env=World(c['params'])
    try:
        obs=env.reset(c['layout'],z['q'][0])
        np.testing.assert_array_equal(obs['pose'],z['pose'][0])
        for i,a in enumerate(z['commands'],1):
            obs=env.step(a)
            np.testing.assert_array_equal(obs['pose'],z['pose'][i])
            np.testing.assert_array_equal(obs['q'],z['q'][i])
            np.testing.assert_allclose(obs['tcp'],z['tcp'][i],atol=1e-10)
    finally:env.close()
    dump(f/'online.json',dict(steps=i,pose='exact',q='exact',tcp_atol=1.e-10))
    print('ONLINE MATCH',i,flush=True)
