"""Descriptive comparison of 16-vote batches and two pooled eight-vote batches."""
from build import ROOT,HERE,MODELS,SOURCES,np,gzip,json,Pool
from curves import policies,write
N={'pop':14267,'triv':17944}
spec={'b8':8,'c8':8,'c16':16,'b16':16}
def leaders(x):
    c=(x[...,None,:]==x[...,None]).sum(-1,dtype=np.int16)*(x>=0)
    k=c.max(-1)
    w=np.where((x>=0)&(c==k[...,None]),x,4096).min(-1)
    return w,k
def reduce(x,h):
    K=x.shape[-1]; out=np.zeros((2,6,2*K,2))
    for start in range(0,len(x),384):
        v=x[start:start+384]
        hit=(h[start:start+384,...,None]&(1<<np.arange(K)))>0
        w,_=leaders(v)
        same=(w[:,0]==w[:,1])&(w[:,0]!=4096)
        y=np.concatenate([v[:,0],v[:,1]],axis=2)
        z,k=leaders(y)
        right=((y==z[...,None])&np.concatenate([hit[:,0],hit[:,1]],axis=2)).any(2)
        assert np.all(~same|(z==w[:,0]))
        for j,valid in enumerate([k>0,same]):
            i,a=np.where(valid);u=2*K-k[i,a]
            np.add.at(out[j,:,:,0],(a,u),1)
            np.add.at(out[j,:,:,1],(a,u),right[i,a])
    return out/len(x)
def job(m):
    result={}
    for t in SOURCES:
        x={k:np.full((N[t],2,6,size),-9,np.int16) for k,size in spec.items()}
        h={k:np.zeros(a.shape[:-1],np.int64) for k,a in x.items()}
        for folder in ['votes/analysis','prefix/analysis/matched']:
            with gzip.open(ROOT.parent/folder/f'{m}-{t}.jsonl.gz') as fp:
                for uid,rows in map(json.loads,fp):
                    for i,record in rows:
                        items=record if folder=='votes/analysis' else {'b16':record}
                        for k,a in items.items():
                            x[k][i]=[[row for mask,row in group] for group in a]
                            h[k][i]=[[mask for mask,row in group] for group in a]
        for k,v in x.items():
            assert v.min()>=-1 and v.max()<4096
            if spec[k]==8:result[t,k]=reduce(v,h[k])
            else:
                out=np.zeros((6,16,2))
                for start in range(0,len(v),256):
                    a=v[start:start+256]
                    hit=(h[k][start:start+256,...,None]&(1<<np.arange(16)))>0
                    w,b=leaders(a)
                    good=((a==w[...,None])&hit).any(3)
                    i,r,j=np.where(b>0)
                    u=16-b[i,r,j]
                    np.add.at(out[...,0],(j,u),1)
                    np.add.at(out[...,1],(j,u),good[i,r,j])
                result[t,k]=out/(2*len(v))
    return result
if __name__=='__main__':
    models=['q8','l31','rl']
    with Pool(2) as p:results=p.map(job,models)
    rows=[]
    for mode in ['b','c']:
        y=np.stack([[r[t,mode+'8'] for r in results] for t in SOURCES])[:,None,...]
        z=np.stack([[r[t,mode+'16'] for r in results] for t in SOURCES])[:,None,...]
        policies3=np.concatenate((y,z[:,:,:,None]),3)
        for f in [.5,1.]:
            prec,cov=policies(policies3,f)
            for i,m in enumerate(models):
                for j,label in enumerate(['IID','Coord_mean','Arithmetic','Lattice','Stratified','Prefix-Sorted','Prefix-ID']):
                    p,g,s=prec[0,i,:,1:].mean(1) if j==1 else prec[0,i,:,max(0,j-1)]
                    rows.append(dict(model=m,mode=['Mix','Chat'][mode=='c'],rate=f,rule=label,coverage=cov[0,i],pool=p,gate=g,single=s,single_minus_pool=s-p,single_minus_gate=s-g))
        for label in ['IID','Coord_mean']:
            for f in [.5,1.]:
                sub=[r for r in rows[-42:] if r['rule']==label and r['rate']==f]
                print(mode,label,f,np.mean([[r[k] for k in ['coverage','pool','gate','single','single_minus_pool','single_minus_gate']] for r in sub],0))
    write('batch_16.csv',rows)
