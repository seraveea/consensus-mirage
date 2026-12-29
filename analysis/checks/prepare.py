"""Rebuild all selection histograms from integer ranks, correct masks and cluster indices."""
from build import *
def process(arm,m,s):
    d=np.load(CACHE/f'votes_{arm}_{m}_{s}.npz',allow_pickle=False)
    x,h,cl=[np.ascontiguousarray(d[k]) for k in ['x','h','cl']]
    N,C=(14267,10392) if s=='pop' else (17944,9961)
    nr=8 if arm=='qa' else 4
    assert x.shape==(2,N,nr,6,8) and h.shape==x.shape[:-1] and cl.shape==(N,)
    assert x.dtype==np.int16 and h.dtype==np.uint8 and cl.dtype==np.int32
    assert x.min()>=-1 and x.max()<4096 and np.array_equal(np.unique(cl),np.arange(C))
    assert not (((h[...,None]>>np.arange(8))&1).astype(bool)&(x<0)).any()
    npath=CACHE/f'n_{s}.npy'
    n=np.bincount(cl)
    if npath.exists():np.testing.assert_array_equal(np.load(npath),n)
    np.save(npath,n)
    lib=ct.CDLL(str(HERE/'libvotes.so'))
    lib.hist.argtypes=[ct.c_int]*2+[ct.c_void_p]*4;lib.hist.restype=None
    out=np.zeros((2,C,2,6,16,2),np.float32)
    for j in range(2):lib.hist(nr,N,x[j].ctypes.data,h[j].ctypes.data,cl.ctypes.data,out[j].ctypes.data)
    assert np.all(out[:,:,0]>=out[:,:,1])
    target=CACHE/f'{arm}_{m}_{s}.npy'
    if target.exists():np.testing.assert_array_equal(np.load(target),out)
    np.save(target,out)
    print(arm,m,s)
if __name__=='__main__':
    for a in ['qa','low','high']:
        for m in MODELS:
            for s in SOURCES:process(a,m,s)
