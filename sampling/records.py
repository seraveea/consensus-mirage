"""One observation per source row, tied to the original benchmark index. No score strings needed."""
import os,sys,hashlib,gzip,json,time
from pathlib import Path
import numpy as np
from policy import source_plan
ROOT=Path(__file__).resolve().parents[1]
OLD=(ROOT/'full' if (ROOT/'full').exists() else ROOT.parent/'full').resolve()
sys.path.insert(1,str(OLD/'code'))
from outcomes import manifest,derived,combine,measures,MODELS,ROWS,FACT,METRICS,UNIQUE
A=ROOT/'analysis'
TASKS=['pop','triv']
GEN='IID Root Tail G4 G10 G6 GChat GMix GShape ArChat ArMix ArQuota Branch LatChat LatQuota StrChat StrQuota Sorted'.split()
ORIG=FACT+[f'Q{j}' for j in range(1,16) if f'Q{j}' not in FACT]
NAMES=ORIG+GEN+['Ours']
COLS=METRICS+['starts']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    add=json.load(open(ROOT/'addition.json'))
    assert sha(ROOT/'plan.json')==add['original']
    assert sha(ROOT/'code/run.py')==add['run_sha256']
    for f,d in json.load(open(ROOT/'plan.json'))['lock'].items():
        if f.startswith('data/'):
            if not (OLD/f).exists():assert f in ('data/pop.jsonl','data/triv.jsonl')
            else:assert sha(OLD/f)==d
        else:assert sha(ROOT/f)==d
    for f in ['analysis/models.json','analysis/ridge.json','code/protocol.py','code/decoders.py','code/evaluate.py','code/engine.py','code/policy.py']:
        assert sha(ROOT/f)==sha(OLD/f)
    return manifest()
def export_records(m,t,items,new):
    group=GEN+['Ours'] if new else ORIG
    Z=np.full((ROWS[t],len(group),len(COLS)),np.nan)
    F=np.zeros((ROWS[t],3))
    folder=A if new else OLD/'analysis'
    ids=[];X=[];Y=[]
    for line in gzip.open(folder/f'{m}-{t}.jsonl.gz'):
        r=json.loads(line);uid=r['id'];ids.append(uid);X.append(r['features']);Y.append(r['pred'])
        assert [i for i,v in r['records']]==items[uid]['idx']
        high=r['pred'][1]>0
        if new:
            assert 1-1e-5<=r['expected']<=16+1e-5
            starts=r['starts']
            assert set(starts)==set(GEN) and min(starts.values())>=1 and max(starts.values())==starts['Branch']==16
            g='G10' if high else 'G4'
            starts['Ours']=starts[g]
            assert starts['Root']==starts[g] and starts['Tail']==starts['IID']
        for idx,d in r['records']:
            F[idx]=[*r['pred'],r['expected'] if new else -1.]
            if new:
                assert set(d)==set(GEN)
                d['Ours']=d[g]
                assert all(len(z[5])==16 for z in d.values())
                votes={v for z in d.values() for v in z[5] if v>=0}
                assert not votes or votes==set(range(max(votes)+1))
                if t=='triv':assert all(len(z[6])==16 and min(z[6])>=0 and max(z[6])<=1 for z in d.values())
            else:
                derived(d,16,r['passed'],high)
                for j in range(1,16):
                    q=combine(d['STD'],d['Base1'],16,j)
                    if f'Q{j}' in d:assert q==d[f'Q{j}']
                    d[f'Q{j}']=q
                assert d['Raised']==d['Q10' if high else 'Q4']
            assert set(d)==set(group)
            Z[idx]=[measures(d[a],1 if a=='Greedy' else 16)+[starts[a] if new else np.nan] for a in group]
    assert sorted(ids)==sorted(items) and len(ids)==UNIQUE[t]
    _,pred=source_plan({a:[x[a] for x in X] for a in X[0]},m)
    assert np.allclose(pred,Y,rtol=1e-10,atol=1e-12)
    assert np.array_equal(pred[:,1]>0,np.asarray(Y)[:,1]>0)
    assert np.isfinite(Z[:,:,:8]).all() and np.isfinite(F).all()
    return Z,F
def cached(m,t,items,new):
    cache=os.environ.get('CACHE13','')
    if not cache:return export_records(m,t,items,new)
    folder=A if new else OLD/'analysis'
    key=hashlib.sha256(''.join(map(sha,[folder/f'{m}-{t}.jsonl.gz',Path(__file__),OLD/'code/outcomes.py',ROOT/'plan.json'])).encode()).hexdigest()
    dest=Path(cache)/(key+'.npz')
    if dest.exists():
        with np.load(dest) as r:return r['z'],r['f']
    dest.parent.mkdir(exist_ok=True,parents=True)
    z,f=export_records(m,t,items,new)
    tmp=dest.with_suffix(f'.{os.getpid()}.npz')
    np.savez(tmp,z=z,f=f);tmp.replace(dest)
    return z,f
def load(m,t,items):
    z0,x0=cached(m,t,items,False)
    z,x=cached(m,t,items,True)
    return np.concatenate([z0,z],axis=1),x,x0
if __name__=='__main__':
    meta=check()
    done=set()
    while True:
        for new in (False,True):
            for t in TASKS:
                for m in MODELS:
                    if (new,t,m) in done:continue
                    if new and not (A/f'{m}-{t}.jsonl.gz').exists():continue
                    cached(m,t,meta[t],new);done.add((new,t,m))
                    print(time.strftime('%T'),'new' if new else 'previous',m,t,UNIQUE[t],ROWS[t],flush=True)
        if len(done)==12:break
        if '--watch' not in sys.argv:raise RuntimeError('Awaiting score files')
        time.sleep(15)
