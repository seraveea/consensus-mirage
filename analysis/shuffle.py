"""Post-plan randomization diagnostics. Exact within-source reallocation across two streams."""
from ballots import *
from stats import dump,B
from analysis import qmeta,paired
from functools import lru_cache
from math import comb
from collections import defaultdict
@lru_cache(200000)
def survive(peak,npeaks,n1,n2,bag):
    # Probability of the unshuffled side winning, including uniform ties.
    if not peak:return 0.
    if n1+n2<peak:return 1.
    tot1,tot2=map(sum,zip(*bag))
    if max(x+y for x,y in bag)<peak:return 1.
    u={(0,0,0):1}
    m1,m2=tot1,tot2
    for x,y in bag:
        m1-=x;m2-=y
        v=defaultdict(int)
        for (a,b,t),w in u.items():
            for i in range(max(n1-a-m1,0),min(n1-a,x,peak)+1):
                for j in range(max(n2-b-m2,0),min(n2-b,y,peak-i)+1):
                    v[a+i,b+j,t+int(i+j==peak)]+=w*comb(x,i)*comb(y,j)
        if not v:return 0.
        u=v
    assert all((a,b)==(n1,n2) for a,b,t in u)
    return sum(z*npeaks/(npeaks+t) for (a,b,t),z in u.items())/(comb(tot1,n1)*comb(tot2,n2))
def repartition(rows,k,b):
    # Index 0 = correct labels and 1 = incorrect labels. Ranks are common across seeds.
    cnt=[];pools=[defaultdict(lambda:[0,0]),defaultdict(lambda:[0,0])]
    for mask,ls in rows:
        assert len(ls)==k
        bins=[Counter(),Counter()];counts=[[0,0],[0,0]]
        for j,x in enumerate(ls):
            if x<0:continue
            side=1-((mask>>j)&1);src=int(j>=k-b)
            bins[side][x]+=1;counts[side][src]+=1;pools[side][x][src]+=1
        cnt.append((bins,counts))
    assert not pools[0].keys()&pools[1].keys()
    bags=[tuple(sorted(map(tuple,d.values()),reverse=True)) for d in pools]
    sums=[0.,0.,0.]
    for bins,counts in cnt:
        if not bins[0]:continue
        if not bins[1]:
            for i in range(3):sums[i]+=.5
            continue
        c,w=[max(d.values()) for d in bins]
        r,s=[list(d.values()).count(q) for d,q in zip(bins,(c,w))]
        sums[0]+=.5*(float(c>w) if c!=w else r/(r+s))
        sums[1]+=.5*survive(c,r,*counts[1],bags[1])
        sums[2]+=.5*(1-survive(w,s,*counts[0],bags[0]))
    return sums
def reduce_file(m,t,meta,new):
    dest=files(m,t,new)
    tmp=os.environ.get('BALLOT_CACHE')
    if tmp:
        key=hashlib.sha256(('shuffle'+sha(dest)+sha(Path(__file__))).encode()).hexdigest()
        f=Path(tmp)/(key+'.npz')
        if f.exists():
            with np.load(f) as z:return dict(z)
    out={tag:np.full((ROWS[t],6,3),np.nan) for tag,k,b in (PLANS if new else [OLD])}
    for uid,records in map(json.loads,gzip.open(dest)):
        assert [i for i,v in records]==meta[uid]['idx']
        for i,groups in records:
            for tag,k,b in (PLANS if new else [OLD]):
                pair=groups[tag] if new else groups
                out[tag][i]=[repartition(v,k,b) for v in zip(*pair)]
    assert all(np.isfinite(x).all() for x in out.values())
    if tmp:
        f.parent.mkdir(exist_ok=True,parents=True)
        path=f.with_suffix(f'.{os.getpid()}.npz')
        np.savez(path,**out);path.replace(f)
    return out
def run():
    integrity()
    meta=check()
    mods=set(MODELS).intersection(sys.argv) or set(MODELS)
    early='--old' in sys.argv
    res={};rows=[]
    for new in ([False] if early else [False,True]):
        for m in sorted(mods):
            for t in TASKS:
                while '--wait' in sys.argv and not files(m,t,new).exists():time.sleep(10)
                for tag,q in reduce_file(m,t,meta[t],new).items():
                    res[tag,m,t]=q
                    for arm,(u,r,l) in zip(ARMS,q.mean(0)):
                        rows.append(dict(panel=tag,model=m,task=t,arm=arm,uniform=u,wrong=r,correct=l))
                print(m,t,new,survive.cache_info(),flush=True)
    if len(mods)<3:return
    folder=HERE/'logs/early' if early else A
    totals=[]
    for tag,_,_ in ([OLD] if early else allplans):
        rng=np.random.default_rng(81011)
        for t in TASKS:
            x=np.mean([res[tag,m,t] for m in MODELS],axis=0)
            a=paired(np.column_stack([np.ones(len(x)),x.reshape(len(x),-1)]),qmeta(t,meta[t]).cluster.values,rng,B)
            y=(a[:,1:]/a[:,[0]]).reshape(B+1,6,3)
            if t==TASKS[0]:agg=y/2
            else:agg+=y/2
        for j,arm in enumerate(ARMS):
            z=agg[:,j]-(agg[:,0] if j else 0.)
            for name,q in zip(['original','wrong','correct','wrong_loss','correct_loss','difference'],
                                [*z.T,z[:,0]-z[:,1],z[:,0]-z[:,2],z[:,2]-z[:,1]]):
                lo,hi=np.quantile(q[1:],[.025,.975])
                totals.append(dict(panel=tag,arm=arm,metric=name,estimate=q[0],lo=lo,hi=hi))
        print(tag,'shuffle complete',flush=True)
    dump('redistribution',rows,folder);dump('shuffle',totals,folder)
if __name__=='__main__':run()
