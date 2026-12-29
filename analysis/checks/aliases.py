"""Sensitivity to merging all marked-correct candidates before plurality voting.
Privileged information for scoring diagnostics only, not an available deployment rule.
"""
from build import *
from curves import write,policies
def count(m):
    lib=ct.CDLL(str(HERE/'libvotes.so'))
    lib.hist.argtypes=[ct.c_int]*2+[ct.c_void_p]*4;lib.hist.restype=None
    records=[]
    for t,N in [('pop',14267),('triv',17944)]:
        cl=np.zeros(N,dtype=np.int32)
        x=np.full((2,N,8,6,8),-9,np.int16)
        h=np.zeros((2,2,N,8,6),np.uint8)
        with gzip.open(ROOT/'analysis'/f'qa{m}-{t}.jsonl.gz') as f:
            for uid,rows,_ in map(json.loads,f):
                for i,r in rows:
                    for j,p in enumerate(['b8','c8']):
                        x[j,i]=[[v for _,v in rule] for rule in r[p]['exact']]
                        for k,name in enumerate(['exact','mention']):
                            h[k,j,i]=[[mask for mask,v in rule] for rule in r[p][name]]
        assert x.min()>=-1 and x.max()<4096 and (h[1]|h[0]==h[1]).all()
        z=np.zeros((2,3,2,2,6,16,2),np.float32)
        for k in (0,1):
            hit=(((h[k,...,None]>>np.arange(8,dtype=np.uint8))&1)>0)
            assert (x[hit]>=0).all()
            lo=np.where(hit,x,4096).min(axis=(2,3,4),keepdims=True)
            hi=np.where(hit,x,-1).max(axis=(2,3,4),keepdims=True)
            for l,canon in enumerate([None,lo,hi]):
                y=x if l==0 else np.ascontiguousarray(np.where(hit,canon,x),dtype=np.int16)
                for j in (0,1):
                    lib.hist(8,N,y[j].ctypes.data,h[k,j].ctypes.data,cl.ctypes.data,z[k,l,j].ctypes.data)
        records.append(z.astype(float)/(28*N))
    return np.stack(records)
if __name__=='__main__':
    with Pool(3) as pool:a=np.concatenate(pool.map(count,MODELS),axis=3)
    rows=[];fixed=[]
    original=a[:,0,0,None,: ,1,:,:,0].sum(-1).min(-1)
    for k,name in enumerate(['exact','mention']):
        for l,how in enumerate(['original','merge_earliest','merge_latest']):
            y=a[:,k,l,None]
            q,rate=policies(y,1.)
            v=q[0];p=v[:,0];g=v[:,1]
            j=y[:,0,:,1,:,:,0].sum(-1)-y[:,0,:,1,:,:,1].sum(-1)
            j=j.mean(0)*100
            for i in range(10):
                cost=(g[i,1:]-p[i,1:]).mean()
                dp=p[i,1:].mean()-p[i,0]; dg=g[i,1:].mean()-g[i,0]
                rows.append(dict(scoring=name,mode=how,model=MODELS[i//2],panel=['Mix','Chat'][i%2],dJ=j[i,1:].mean()-j[i,0],common=rate[0,i],cost=cost,dp=dp,dg=dg,interaction=dg-dp,net_err=-cost*rate[0,i]/10))
            rates=y[:,:,:,1,:,:,0].sum(-1).min(-1)
            assert np.all(rates+1e-12>=original)
            # Freeze the target separately for each source, model and start at the original rates.
            w,c=policies(y,original/rates)
            for i in range(10):
                p,g=w[0,i];cost=(g[1:]-p[1:]).mean()
                dp=p[1:].mean()-p[0];dg=g[1:].mean()-g[0]
                fixed.append(dict(scoring=name,mode=how,model=MODELS[i//2],panel=['Mix','Chat'][i%2],dJ=j[i,1:].mean()-j[i,0],target=c[0,i],cost=cost,dp=dp,dg=dg,interaction=dg-dp,net_err=-cost*c[0,i]/10))
            for panel in ['all','Chat']:
                f=[r for r in rows[-10:] if panel=='all' or r['panel']==panel]
                print(name,how,panel,np.round([np.mean([r[h] for r in f]) for h in ['dJ','common','cost','dp','dg','interaction','net_err']],4),sum(r['cost']<0 for r in f),flush=True)
    write('alias_merge.csv',rows)
    write('alias_fixed.csv',fixed)
