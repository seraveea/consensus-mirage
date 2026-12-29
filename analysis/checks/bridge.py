from build import MODELS,SOURCES,CACHE,HERE,ct,np,Pool
lib=ct.CDLL(str(HERE/'libbridge.so'))
lib.bridge.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
lib.bridge.restype=None
def measure(x,h,first):
    y=np.zeros((len(x),6,16))
    assert x.shape==(len(x),8,6,8) and h.shape==x.shape[:-1]
    assert x.dtype==np.int16 and h.dtype==np.uint8 and x.flags.c_contiguous and h.flags.c_contiguous
    lib.bridge(len(x),first,x.ctypes.data,h.ctypes.data,y.ctypes.data)
    assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1+1.e-12
    for a,b in [(0,2),(2,4),(4,6)]:
        assert np.all(y[...,a:a+2]+1.e-12>=y[...,b:b+2])
    assert np.all(y[...,0:2]+1.e-12>=y[...,2:4]+y[...,8:10])
    return y
def run(task):
    s,m=task
    data=np.load(CACHE/f'votes_qa_{m}_{s}.npz')
    x,h,cl=data['x'],data['h'],data['cl']
    n=np.load(CACHE/f'n_{s}.npy')
    np.testing.assert_array_equal(np.bincount(cl),n)
    z=np.zeros((len(n),2,6,16))
    for j,first in enumerate([3,8]):
        y=measure(x[j],h[j],first)
        np.add.at(z[:,j],cl,y)
        prior=HERE.parent/f'cross/{s}_{m}.npz'
        if prior.exists():
            base=np.load(prior)['z']
            np.testing.assert_allclose(z[:,j,:,13:15],base[:,j,:,2:4],rtol=0,atol=1e-10)
            print(s,m,first,'replicated all prior 24-pair cluster estimates',flush=True)
        else:
            print(s,m,first,'cluster sums ready for aggregate verification',flush=True)
    np.save(CACHE/f'bridge_{m}_{s}.npy',z)
if __name__=='__main__':
    with Pool(2) as p:p.map(run,[(s,m) for m in MODELS for s in SOURCES],chunksize=1)
