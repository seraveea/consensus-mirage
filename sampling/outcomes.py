"""Reconstruct every arm from compact generation scores. Only NumPy and the standard library."""
import json,sys,hashlib,gzip,os,tempfile
from pathlib import Path
from collections import Counter
from math import comb
import numpy as np
from policy import source_plan
R=Path(__file__).resolve().parents[1]
A=R/'analysis'
MODELS=['q8','rl','l31']
TASKS=['pop','triv','gsm']
ROWS=dict(pop=14267,triv=17944,gsm=1319)
UNIQUE=dict(pop=13068,triv=9961,gsm=1319)
METRICS='draw passk vote first strict alt_draw alt_pass alt_first full_f1 first_f1 cap format_err empty types pass2 pass4 pass8'.split()
FACT='Greedy STD Tuned HP Gate Fixed Base1 Shape P1 Q1 Q4 Q6 Q10 Adaptive Raised'.split()
MATH='Greedy STD Fixed Base1 Shape P1 Q2 Q3 Q5 Raised'.split()
def sha(b):return hashlib.sha256(b).hexdigest()
def manifest():
    plan=json.load(open(R/'plan.json'))
    for name,digest in plan['files'].items():
        p=R/name
        if not p.exists() and name in {'data/'+t+'.jsonl' for t in TASKS}:continue
        assert sha(p.read_bytes())==digest,name
    meta=[json.loads(s) for s in open(R/'data/manifest.jsonl')]
    assert len(meta)==len({x['id'] for x in meta})==sum(UNIQUE.values())
    out={}
    for t in TASKS:
        items=[x for x in meta if x['task']==t]
        assert len(items)==UNIQUE[t]
        assert sorted(i for r in items for i in r['idx'])==list(range(ROWS[t]))
        assert all(len(r['idx'])==len(r['source_id']) for r in items)
        assert all(not r['fresh'] or (not r['historical'] and r['cohort']=='-') for r in items)
        assert sum(r['fresh'] for r in items)==dict(pop=2585,triv=2557,gsm=0)[t]
        assert len({r['cluster'] for r in items if r['fresh']})==dict(pop=2431,triv=2557,gsm=0)[t]
        assert not ({r['cluster'] for r in items if r['fresh']} & {r['cluster'] for r in items if r['historical'] or r['cohort']!='-'})
        out[t]={r['id']:r for r in items}
    return out
def combine(x,y,k,j):
    # Use first k-j independent STD and first j Base1 draws.
    i=k-j
    return [(a&((1<<i)-1))|((b&((1<<j)-1))<<i) for a,b in zip(x[:5],y[:5])]+[a[:i]+b[:j] for a,b in zip(x[5:],y[5:])]
def derived(d,k,passed,high):
    choices=(1,4,6,10) if k==16 else (2,3,5)
    for j in choices:d['Q'+str(j)]=combine(d['STD'],d['Base1'],k,j)
    if k==16:
        d['HP']=d['Gate' if passed else 'STD']
        d['Adaptive']=d['Q6' if high else 'Q1']
        d['Raised']=d['Q10' if high else 'Q4']
    else:d['Raised']=d['Q5' if high else 'Q2']
    return d
def subs(k,h,n):return 1-comb(k-h,n)/comb(k,n) if n<=k else float('nan')
curve={(k,h):[subs(k,h,n) for n in (2,4,8)] for k in [1,8,16] for h in range(k+1)}
def measures(rec,k):
    hit,fmt,cap,empty,alt,votes=rec[:6]
    assert len(votes)==k and all(0<=v<1<<k for v in rec[:5])
    assert hit&(cap|empty)==0 and alt&cap==0
    counts=Counter(votes)
    counts.pop(-1,None)
    if counts:
        w=min(counts,key=lambda a:(-counts[a],a))
        vote=any(v==w and (hit>>i)&1 for i,v in enumerate(votes))
    else:vote=False
    h=hit.bit_count()
    f1=rec[6] if len(rec)>6 else None
    return [h/k,int(hit>0),int(vote),hit&1,int(hit&fmt!=0),alt.bit_count()/k,int(alt>0),alt&1,
        sum(f1)/k if f1 else np.nan,f1[0] if f1 else np.nan,cap.bit_count()/k,1-fmt.bit_count()/k,
        empty.bit_count()/k,len(counts),*curve[k,h]]
def reduce_model(m,t,items):
    k,arms=(8,MATH) if t=='gsm' else (16,FACT)
    metrics=np.empty((ROWS[t],len(arms),len(METRICS)),float)
    features=np.empty((ROWS[t],4),float)
    ids=[];X=[];Y=[]
    with gzip.open(A/f'{m}-{t}.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);key=r['id'];orig=items[key]
            ids.append(key);X.append(r['features']);Y.append(r['pred'])
            assert [i for i,_ in r['records']]==orig['idx']
            assert r['passed'] in ([0,1] if k==16 else [None])
            for idx,d in r['records']:
                features[idx]=[*r['pred'],r['passed'] if k==16 else 0,r['lam']]
                assert set(d)==set(arms[:9 if k==16 else 6])-{'HP'}
                pool=[v for a in d.values() for v in a[5] if v>=0]
                assert not pool or set(pool)==set(range(max(pool)+1))
                if t=='triv':assert all(len(a[6])==len(a[5]) and min(a[6])>=0 and max(a[6])<=1 for a in d.values())
                derived(d,k,r['passed'],r['pred'][1]>0)
                assert set(d)==set(arms)
                metrics[idx]=[measures(d[a],1 if a=='Greedy' else k) for a in arms]
    assert sorted(ids)==sorted(items)
    q,y=source_plan({a:[x[a] for x in X] for a in X[0]},m)
    assert np.allclose(y,Y,rtol=1e-10,atol=1e-12) and np.array_equal(q.sum(1),np.where(np.array(Y)[:,1]>0,10,4))
    assert np.isfinite(features).all() and np.isfinite(metrics[:,:,:8]).all()
    return features,metrics
def model(m,t,items):
    cache=os.getenv('OUTCOME_CACHE')
    if not cache:return reduce_model(m,t,items)
    path=Path(cache);path.mkdir(exist_ok=True,parents=True)
    uid=sha((A/f'{m}-{t}.jsonl.gz').read_bytes()+Path(__file__).read_bytes()+ (R/'plan.json').read_bytes())
    f=path/(uid+'.npz')
    if not f.exists():
        a,b=reduce_model(m,t,items)
        with tempfile.NamedTemporaryFile(dir=path,delete=False) as tmp:
            np.savez(tmp,x=a,y=b)
        Path(tmp.name).replace(f)
    with np.load(f) as z:return z['x'],z['y']
if __name__=='__main__':
    import time
    data=manifest()
    done=set()
    while True:
        for t in TASKS:
            for m in MODELS:
                if (t,m) not in done and (A/f'{m}-{t}.jsonl.gz').exists():
                    model(m,t,data[t]);done.add((t,m));print('verified',m,t,len(data[t]),ROWS[t],flush=True)
        if len(done)==9:break
        if '--follow' not in sys.argv:raise RuntimeError('Missing score records')
        time.sleep(10)
