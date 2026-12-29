"""Post-review wrong-label reallocation, preserving each first-token source.
Reconstruct the paper's same-pool contrast, then cross independent pools.
"""
from pathlib import Path
import os,sys,csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'checks'))
from build import ROOT,MODELS,SOURCES,np,ct,gzip,json,Pool
from curves import write
lib=ct.CDLL(str(HERE/'libpools.so'))
lib.measure.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
lib.measure.restype=None
lib.fresh.argtypes=lib.measure.argtypes
lib.fresh.restype=None
def measure(x,h,first):
    out=np.zeros((len(h),6,4))
    assert x.dtype==np.int16 and h.dtype==np.uint8 and x.flags.c_contiguous and h.flags.c_contiguous
    assert x.shape[1] in [4,8]
    fn=lib.measure if x.shape[1]==8 else lib.fresh
    fn(len(h),first,x.ctypes.data,h.ctypes.data,out.ctypes.data)
    return out
def process(task):
    t,m,arm=task if len(task)==3 else (*task,"qa")
    nr=8 if arm=="qa" else 4
    N={'triv':17944,'pop':14267}[t]
    with open(ROOT/'data/manifest.jsonl') as f:
        mf={r['id']:r for r in map(json.loads,f) if r['task']==t}
    ids={name:i for i,name in enumerate(sorted({r['cluster'] for r in mf.values()}))}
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
    assert cl.min()==0 and x.min()>=-1
    v=np.stack([measure(x[j],h[j],first) for j,first in enumerate([3,8])],axis=1)
    assert np.isfinite(v).all() and (v>=0).all() and (v<=1).all()
    z=np.zeros((len(ids),2,6,4))
    np.add.at(z,cl,v)
    print(t,m,flush=True)
    stem='' if arm=='qa' else arm+'_'
    np.savez(HERE/f'{stem}{t}_{m}.npz',n=np.bincount(cl),z=z)
def report():
    def data(t):
        sets=[np.load(HERE/f'{t}_{m}.npz') for m in MODELS]
        for d in sets:np.testing.assert_array_equal(d['n'],sets[0]['n'])
        return sets[0]['n'],np.concatenate([d['z'] for d in sets],axis=1)
    samples=[data(t) for t in SOURCES]
    point=sum(z.sum(0)/n.sum() for n,z in samples)/2
    def read(f):
        with open(HERE.parent/'figure_inputs'/f) as h:return list(csv.DictReader(h))
    joint=read('joint.csv')
    rows=[]
    for i,m in enumerate(MODELS):
        for j,p in enumerate(['b8','c8']):
            for a,b in zip(point[2*i+j],[d for d in joint if d['model']==m and d['panel']==p and d['arm']!='mean']):
                np.testing.assert_allclose(a[:2],[float(b['repeat']),float(b['redistrib_wrong'])],atol=2e-10,rtol=0)
                rows.append(dict(model=m,panel=p,rule=b['arm'],observed=a[0],same=a[1],observed_cross=a[2],independent=a[3]))
    assert len(rows)==60
    with open(HERE/'per_rule.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('Verified original 120 same-pool estimates for all 60 cells against joint.csv.')
    metrics=['observed','same','observed_cross','independent','drop_independent','same_minus_independent','iid_independent_minus_observed']
    def calc(z):
        a,b,c,d=(z[:,1:].mean(1)-z[:,0]).T
        return np.stack([a,b,c,d,c-d,b-d,z[:,0,3]-z[:,0,2]],-1)
    est=100*calc(point)
    np.testing.assert_allclose((est[:,0]+6*est[:,2])/7,[6.743,9.584,6.593,8.301,4.084,6.805,5.982,7.981,5.222,9.419],atol=.000501,rtol=0)
    print('Verified 10 all-pairs contrasts against Table 1.')
    print(np.round(est,4),est.mean(0),flush=True)
    B=50000
    boots=[]
    for (n,z),seed in zip(samples,[712841,712842]):
        a=calc(z.reshape(-1,6,4)).reshape(len(n),-1)
        y=np.column_stack([n,a])
        rng=np.random.default_rng(seed)
        blocks=[]
        for i in range(0,B,256):
            k=len(n);r=min(B-i,256)
            draws=rng.integers(0,k,(r,k),dtype=np.int32)+np.arange(r,dtype=np.int32)[:,None]*k
            counts=np.bincount(draws.ravel(),minlength=r*k).reshape(r,k)
            s=counts@y
            blocks.append(s[:,1:]/s[:,:1])
        boots.append(np.concatenate(blocks))
    v=50*(boots[0]+boots[1]).reshape(B,10,len(metrics))
    v=np.concatenate((v,v.mean(1,keepdims=True)),axis=1)
    est=np.vstack((est,est.mean(0)))
    se=v.std(0,ddof=1)
    crit=np.quantile((abs(v-est)/se).max((1,2)),.95)
    with open(HERE/'cross_pool.csv','w') as f:
        w=csv.writer(f);w.writerow(['model','start','metric','pp','lo','hi','draws','critical'])
        for (i,j),e in np.ndenumerate(est):
            h=crit*se[i,j]
            w.writerow([MODELS[i//2] if i<10 else 'mean',['Mix','Chat'][i%2] if i<10 else 'all',metrics[j],e,e-h,e+h,B,crit])
    print('77 simultaneous contrasts. Critical multiplier',crit)
if __name__=='__main__':
    if not os.environ.get('REUSE_POOLS'):
        with Pool(4) as p:p.map(process,[(t,m) for t in SOURCES for m in MODELS])
    report()
