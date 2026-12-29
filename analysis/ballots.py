"""Reconstruct label counts. -1 is an abstention and is never a valid answer class."""
from spec import *
import gzip,time,os
from collections import Counter
from analysis import check,MODELS,TASKS,ROWS,UNIQUE,np,pd
A=HERE/'analysis'
OLD=('b16',16,10)
allplans=[OLD]+PLANS
fields='passk vote draw uniform merge_good merge_bad merge_both H C W E A D M lead class_uniform majority unique_win tied_win'.split()
def outcome(mask,ranks,k):
    assert len(ranks)==k and 0<=mask<1<<k
    v=Counter(ranks);e=v.pop(-1,0)
    yes={x for j,x in enumerate(ranks) if mask&(1<<j)}
    h=mask.bit_count()
    assert all(x>=0 for x in v) and -1 not in yes and sum(v[x] for x in yes)==h
    c=max((v[x] for x in yes),default=0)
    w=max((n for x,n in v.items() if x not in yes),default=0)
    ct=sum(v[x]==c for x in yes)
    wt=sum(a==w for x,a in v.items() if x not in yes)
    t=max(c,w)
    top=[x for x,n in v.items() if n==t]
    win=int(bool(top) and min(top) in yes)
    u=len(yes.intersection(top))/len(top) if top else 0.
    y=k-e-h
    mg=float(h>w) if h!=w else (1/(1+wt) if h else 0.)
    mb=float(c>y) if c!=y else (ct/(ct+1) if c else 0.)
    both=float(h>y) if h!=y else (0.5 if h else 0.)
    vals=sorted(v.values(),reverse=True)
    lead=t-(vals[1] if len(vals)>1 else 0)
    assert mg+1e-12>=u>=mb-1e-12 and mg>=both>=mb
    return (h>0,win,h/k,u,mg,mb,both,h,c,w,e,h-c,y-w,c-w,lead,len(yes)/len(v) if v else 0.,
            win and t*2>k,win and len(top)==1 and t*2<=k,win and len(top)>1)
def files(m,t,new):
    return (A if new else PRE/'analysis/matched')/f'{m}-{t}.jsonl.gz'
def unpack(m,t,meta,new):
    path=files(m,t,new);plans=PLANS if new else [OLD]
    q={key:np.full((ROWS[t],2,6,len(fields)),np.nan) for key,k,b in plans}
    seen=set()
    for uid,out in map(json.loads,gzip.open(path)):
        assert uid not in seen and [i for i,_ in out]==meta[uid]['idx']
        seen.add(uid)
        for i,groups in out:
            if not new:groups={'b16':groups}
            assert list(groups)==[p[0] for p in plans]
            for key,k,_ in plans:
                r=groups[key]
                assert len(r)==2 and all(len(x)==6 for x in r)
                q[key][i]=[[outcome(mask,v,k) for mask,v in run] for run in r]
    assert seen==set(meta) and len(seen)==UNIQUE[t]
    for key,k,b in plans:
        z=q[key];get=lambda s:z[...,fields.index(s)]
        assert np.isfinite(z).all()
        assert np.array_equal(get('M'),2*get('H')-k+get('E')+get('D')-get('A'))
        assert np.array_equal(get('vote'),get('majority')+get('unique_win')+get('tied_win'))
        if not new:
            f=pd.read_csv(PRE/'analysis/matched-scores.csv').set_index(['task','model','scope','arm'])
            for j,lab in enumerate(['primary seed','repeat seed']):
                tmp=f.loc[t,m,lab].loc[ARMS,['passk','vote','draw']].values
                np.testing.assert_allclose(z[:,j,:,:3].mean(0),tmp,atol=1e-9,rtol=0)
    return q
def reduce(m,t,meta,new):
    tmp=os.environ.get('BALLOT_CACHE')
    if not tmp:return unpack(m,t,meta,new)
    c=Path(tmp);c.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256((''.join(sha(f) for f in [files(m,t,new),Path(__file__),HERE/'plan.json'])).encode()).hexdigest()
    target=c/(key+'.npz')
    if not target.exists():
        z=unpack(m,t,meta,new)
        f=c/(key+f'.{os.getpid()}.npz')
        np.savez(f,**z);f.replace(target)
        return z
    with np.load(target) as f:return dict(f)
if __name__=='__main__':
    integrity();meta=check()
    cells={(m,t) for m in MODELS if not set(sys.argv[1:]).intersection(MODELS) or m in sys.argv[1:] for t in TASKS}
    for new in [False,True]:
        for m,t in sorted(cells):
            while '--wait' in sys.argv and not files(m,t,new).is_file():time.sleep(12)
            reduce(m,t,meta[t],new)
            print(m,t,'new' if new else 'previous',ROWS[t],'checked',flush=True)
