"""Cross-fitted QA decomposition into strict plurality wins and wins requiring ties."""
from build import ROOT,HERE,CACHE,MODELS,SOURCES,Pool,gzip,json,os,np
from curves import write
groups=['low','narrow_correct_priority','narrow_wrong_priority','narrow_second_wrong','narrow_nonunique_second','larger_margin','mid','upper']
features=['mass','strict_win','tied_win','total_win','both_strict','any_tie','total_mode','non_strict_to_strict','strict_to_non_strict']
def split(x,h):
    # IID reference: 32 votes. Evaluation: four independent rounds per sampler.
    v=x[:,:4,0,:].reshape(-1,32)
    hit=((h[:,:4,0,None]>>np.arange(8))&1).reshape(-1,32)
    n=len(v);ix=np.arange(n)
    count=(v[:,:,None]==v[:,None,:]).sum(2)*(v>=0)
    a=count.argmax(1);lead=v[ix,a]; freq=count[ix,a]
    rest=np.where(v==lead[:,None],0,count)
    b=rest.argmax(1);runner=v[ix,b]; second=rest[ix,b]
    third=np.where(v==runner[:,None],0,rest).max(1)
    ok=(freq>second)&(hit[ix,a]==0)
    low=ok&(freq<16)
    near=low&((freq-second)<3.2)
    good=(hit[ix,b]==1)
    unique=near&(second>third)
    labels=[low,unique&good&(runner<lead),unique&good&(runner>lead),unique&~good,
            near&~unique,low&~near,ok&(freq>=16)&(freq<20),ok&(freq>=20)]
    assert np.array_equal(sum(labels[1:6]),low.astype(int))
    y=x[:,4:,:,:]
    w=lead[:,None,None,None]
    z=(y[...,None,:]==y[...,None]).sum(-1)*(y>=0)
    peak=z.max(-1)
    score=(y==w).sum(-1)
    best=np.where((y>=0)&(z==peak[...,None]),y,4096).min(-1)
    win=(best==w[...,0])
    strict=score>np.where(y==w,0,z).max(-1)
    assert np.all(~strict|win|~ok[:,None,None])
    def twice(k):
        c=k.sum(1)
        return c*(c-1)/12.
    def delta(t):return t[:,1:].mean(1)-t[:,0]
    s=delta(strict.mean(1));v=delta(win.mean(1))
    both=delta(twice(strict));total=delta(twice(win))
    # Compare strict wins on corresponding streams (paired changes, not individual causal transitions).
    up=(~strict[:,:,:1]&strict[:,:,1:]).mean((1,2))
    down=(strict[:,:,:1]&~strict[:,:,1:]).mean((1,2))
    assert np.allclose(up-down,s)
    data=np.stack([np.ones(n),s,v-s,v,both,total-both,total,up,down],-1)
    return np.stack(labels,1)[:,:,None]*data[:,None,:]
def model(m):
    for t,N,C in [('pop',14267,10392),('triv',17944,9961)]:
        with open(ROOT/'data/manifest.jsonl') as f:
            mf={r['id']:r for r in map(json.loads,f) if r['task']==t}
        ids={name:i for i,name in enumerate(sorted({r['cluster'] for r in mf.values()}))}
        cl=np.full(N,-1,dtype=np.int32)
        x=np.full((2,N,8,6,8),-9,np.int16);h=np.zeros(x.shape[:-1],np.uint8)
        with gzip.open(ROOT/'analysis'/f'qa{m}-{t}.jsonl.gz') as f:
            for uid,rows,_ in map(json.loads,f):
                for i,r in rows:
                    cl[i]=ids[mf[uid]['cluster']]
                    for j,p in enumerate(['b8','c8']):
                        runs=r[p]['exact']
                        x[j,i]=[[v for _,v in rule] for rule in runs]
                        h[j,i]=[[mask for mask,v in rule] for rule in runs]
        assert cl.min()==0 and x.min()>=-1
        a=np.zeros((2,C,len(groups),len(features)))
        for j in (0,1):
            ix=[4,5,6,7,0,1,2,3]
            b=(split(x[j],h[j])+split(x[j][:,ix],h[j][:,ix]))/2
            np.add.at(a[j],cl,b)
        np.save(CACHE/f'split_{m}_{t}.npy',a)
def report():
    sizes=[np.load(CACHE/f'n_{s}.npy') for s in SOURCES]
    src=[np.concatenate([np.load(CACHE/f'split_{m}_{s}.npy') for m in MODELS],axis=0).swapaxes(0,1) for s in SOURCES]
    raw=sum(x.sum(0)/n.sum() for x,n in zip(src,sizes))*50.
    rows=[]
    for g,name in enumerate(groups):
        for k,y in enumerate(raw[:,g]):
            row={'model':MODELS[k//2],'panel':['Mix','Chat'][k%2],'stratum':name,**dict(zip(features,y))}
            for j in range(1,7):row['conditional_'+features[j]]=100*y[j]/y[0] if y[0] else ''
            rows.append(row)
        print(name,'mass and raw',raw[:,g,:7].mean(0).round(4),'conditional',(100*raw[:,g,1:7]/raw[:,g,:1]).mean(0).round(3))
    write('split_modes.csv',rows)
    assert abs(raw[:,0,-3].mean()-4.401)<.00051
    # Simultaneous contrasts in all settings, using paired cluster draws.
    rng=[np.random.default_rng(s) for s in (666041,666042)]
    series=[np.column_stack((n,x[:,:,0,[1,2,4,5,6]].reshape(len(n),-1))) for n,x in zip(sizes,src)]
    B=int(os.environ.get('REPS',50000))
    draws=[]
    for p in range(0,B,512):
        mean=0
        for x,r in zip(series,rng):
            b=min(B-p,512);k=len(x)
            picks=r.integers(0,k,(b,k),dtype=np.int32)+np.arange(b,dtype=np.int32)[:,None]*k
            w=np.bincount(picks.ravel(),minlength=b*k).reshape(b,k).astype(float)
            u=w@x;mean=mean+50.*(u[:,1:]/u[:,:1])
        draws.append(mean.reshape(b,10,-1))
    draws=np.concatenate(draws)
    point=raw[:,0][:,[1,2,4,5,6]]
    def expand(z):return np.concatenate((z,z.mean(axis=-2,keepdims=True)),axis=-2)
    draws=expand(draws);point=expand(point)
    se=draws.std(axis=0,ddof=1)
    c=np.quantile((np.abs(draws-point)/se).max(axis=(1,2)),.95)
    rows=[]
    for (k,j),z in np.ndenumerate(point):
        rows.append(dict(setting=MODELS[k//2]+'_'+['Mix','Chat'][k%2] if k<10 else 'Mean',metric=features[[1,2,4,5,6][j]],value=z,sim_lo=z-c*se[k,j],sim_hi=z+c*se[k,j],replicates=B))
    write('split_intervals.csv',rows)
    ratio=100.*draws[:,:,2]/draws[:,:,4];obs=100.*point[:,2]/point[:,4]
    se=ratio.std(axis=0,ddof=1)
    c=np.quantile((np.abs(ratio-obs)/se).max(axis=1),.95)
    write('strict_share.csv',[dict(setting=MODELS[k//2]+'_'+['Mix','Chat'][k%2] if k<10 else 'Mean',share=z,sim_lo=z-c*se[k],sim_hi=z+c*se[k],replicates=B) for k,z in enumerate(obs)])
if __name__=='__main__':
    if not os.environ.get('READ_CACHE'):
        with Pool(3) as pool:pool.map(model,MODELS)
    report()
