"""Cluster-paired coverage curves. G and P here always mean precision, not the cost G-P."""
from build import CACHE,MODELS,SOURCES,HERE,np,os
import csv
B=int(os.environ.get("REPS",50000))
SEED=660317
RATES=np.array([.5,.6,.7,.8,.9,1.])
def read(source,arm):
    n=np.load(CACHE/f'n_{source}.npy')
    x=np.concatenate([np.load(CACHE/f'{arm}_{m}_{source}.npy') for m in MODELS],axis=0)
    return n,np.ascontiguousarray(x.swapaxes(0,1).reshape(len(n),-1))
def weighted(x,n,rng,pairs,b):
    if b==0:w=np.ones((1,len(n)),np.float32)
    else:
        k=len(n)
        picks=rng.integers(0,k,(b,k),dtype=np.int32)+np.arange(b,dtype=np.int32)[:,None]*k
        w=np.bincount(picks.ravel(),minlength=b*k).reshape(b,k).astype(np.float32)
    # w and x contain integer counts. Their products for these sample sizes are exact in float32.
    counts=w@x
    sizes=w@n.astype(np.float32)
    assert np.max(counts)<2**24
    return counts.astype(np.float64)/(sizes[:,None]*pairs)
def policies(y,frac=None,fixed=None):
    # y: source, bootstrap, model/start, policy (P,G), rule, descending support, (count,correct)
    v=y[...,0]
    common=v[:,:,:,1].sum(-1).min(-1)
    target=frac*common if fixed is None else np.full_like(common,fixed)
    assert np.all(common+1e-12>=target)
    running=v.cumsum(axis=-1)-v
    take=np.minimum(v,np.maximum(0,target[...,None,None,None]-running))
    assert np.allclose(take.sum(-1),target[...,None,None])
    good=np.divide(y[...,1],v,where=v>0,out=np.zeros_like(v))
    prec=(good*take).sum(-1).sum(0)/target.sum(0)[...,None,None]*100
    return prec,target.mean(0)*100
def effects(v,cov):
    pooled,gated=v[:,:,0],v[:,:,1]
    p=pooled[:,:,1:].mean(-1)-pooled[:,:,0]
    g=gated[:,:,1:].mean(-1)-gated[:,:,0]
    penalty=gated-pooled
    s=penalty[:,:,1:].mean(-1)
    # Marginal averages across model/start settings; per-1000 rates account for setting-specific coverage.
    values=[cov,g,p,g-p,s,penalty[:,:,0],-s*cov/10]
    z=np.stack([x.mean(1) for x in values],axis=1)
    return np.column_stack([z,100*z[:,3]/z[:,1]])
def table(data,b):
    return np.stack([weighted(x,n,rng,pairs,b) for n,x,rng,pairs in data]).reshape(2,max(1,b),10,2,6,16,2)
def write(name,rows):
    with open(HERE/name,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def setup(arm):
    return [(*read(s,arm),np.random.default_rng(SEED+i),28 if arm=='qa' else 6) for i,s in enumerate(SOURCES)]
def audit(arm):
    data=setup(arm)
    y=table(data,0)
    rows=[]
    for name,z in zip(['combined','pop','triv'],[y,y[:1],y[1:]]):
        for f in RATES:
            p,cov=policies(z,f)
            for a,b in enumerate(['all','Mix','Chat']):
                take=slice(None) if not a else slice(a-1,None,2)
                u=effects(p[:,take],cov[:,take])[0]
                rows.append(dict(stream=arm,source=name,panel=b,level=f,mean_cov=u[0],gated_pp=u[1],pooled_pp=u[2],interaction_pp=u[3],cost_coord_pp=u[4],errors_1k=u[6],share=u[7]))
    subset=y[:,:,:,:, :,:,:]
    # Random thinning in each source to the same Common target, preserving all gates' within-source precision
    cells=subset[:,:,:,1].sum(-2)
    common=cells[...,0].min(-1)
    initial=cells[...,1].sum(0)/cells[...,0].sum(0)
    random=(cells[...,1]/cells[...,0]*common[...,None]).sum(0)/common.sum(0)[...,None]
    ranked=policies(y,1.)[0][:,:,1,:]/100
    thr=[]
    for i in range(10):
        x=[100*(v[0,i,1:].mean()-v[0,i,0]) for v in (initial,random,ranked)]
        thr.append(dict(stream=arm,model=MODELS[i//2],panel=['Mix','Chat'][i%2],initial=x[0],random_balanced=x[1],ranked=x[2],mix_effect=x[1]-x[0],rank_effect=x[2]-x[1]))
    s=np.stack([effects(*policies(y,f)) for f in RATES],axis=1)
    print(arm,'six shares',np.round(s[0,:,-1],2),'raw random ranked',np.mean([[r[k] for k in ('initial','random_balanced','ranked')] for r in thr],axis=0),flush=True)
    return rows,thr
def boot(arm):
    data=setup(arm)
    temp=[]
    for it in [0,*range(1,B+1,256)]:
        z=table(data,0 if not it else min(B+1-it,256))
        temp.append(np.stack([effects(*policies(z,f)) for f in RATES],axis=1))
    return np.concatenate(temp)
def intervals():
    out=[]
    for arm in ['qa','low','high']:
        s=boot(arm)
        for metric,y in [('share',s[:,:,-1]),('change_in_share',np.diff(s[:,:,-1],axis=1)),('interaction',s[:,:,3]),('change_in_interaction',np.diff(s[:,:,3],axis=1)),('coord_cost',s[:,:,4])]:
            se=y[1:].std(axis=0,ddof=1)
            crit=np.quantile((abs(y[1:]-y[0])/se).max(1),.95)
            for i,f in enumerate(RATES[-y.shape[1]:]):
                out.append(dict(stream=arm,metric=metric,level=f,estimate=y[0,i],lo=y[0,i]-crit*se[i],hi=y[0,i]+crit*se[i],reps=B))
        print(arm,'resampling done',flush=True)
    write('curve_ci.csv',out)
if __name__=='__main__':
    r,t=zip(*(audit(a) for a in ['qa','low','high']))
    write('group_grid.csv',sum(r,[]));write('random_thinning.csv',sum(t,[]))
    intervals()
