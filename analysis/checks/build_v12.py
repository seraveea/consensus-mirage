from pathlib import Path
import os,gzip,json,ctypes as ct,numpy as np
from multiprocessing import Pool
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('TRANSFER',HERE.parents[2]/'02-Research/transfer'))
CACHE=Path(os.environ.get('CACHE',HERE/'tmp'))
MODELS=['q8','q14','l31','rl','ol']
SOURCES=['pop','triv']
def hist(args):
    m,arm=args
    nr=8 if arm=="qa" else 4
    lib=ct.CDLL(str(HERE/'libvotes.so'))
    lib.hist.argtypes=[ct.c_int]*2+[ct.c_void_p]*4;lib.hist.restype=None
    for t,N,C in [('pop',14267,10392),('triv',17944,9961)]:
        with open(ROOT/'data/manifest.jsonl') as f:
            mf={r['id']:r for r in map(json.loads,f) if r['task']==t}
        ids={name:i for i,name in enumerate(sorted({r['cluster'] for r in mf.values()}))}
        assert len(ids)==C
        cl=np.full(N,-1,dtype=np.int32)
        x=np.full((2,N,nr,6,8),-9,np.int16);h=np.zeros(x.shape[:-1],np.uint8)
        with gzip.open(ROOT/'analysis'/f'{arm}{m}-{t}.jsonl.gz') as f:
            for uid,rows,_ in map(json.loads,f):
                assert [i for i,r in rows]==mf[uid]['idx']
                for i,r in rows:
                    cl[i]=ids[mf[uid]['cluster']]
                    for j,p in enumerate(['b8','c8']):
                        runs=r[p]['exact']
                        x[j,i]=[[v for _,v in rule] for rule in runs]
                        h[j,i]=[[mask for mask,v in rule] for rule in runs]
        assert cl.min()==0 and x.min()>=-1 and x.max()<4096
        np.savez(CACHE/f"votes_{arm}_{m}_{t}.npz",x=x,h=h,cl=cl)
        out=np.zeros((2,C,2,6,16,2),np.float32)
        for j in range(2):lib.hist(nr,N,x[j].ctypes.data,h[j].ctypes.data,cl.ctypes.data,out[j].ctypes.data)
        assert np.all(out[:,:,0]>=out[:,:,1])
        np.save(CACHE/f'{arm}_{m}_{t}.npy',out)
        if m=='q8' and arm=='qa':np.save(CACHE/f'n_{t}.npy',np.bincount(cl))
        print(arm,m,t,flush=True)
if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    with Pool(4) as pool:pool.map(hist,[(m,a) for a in ('qa','low','high') for m in MODELS])
