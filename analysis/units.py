"""Expand each original source row. Compact vote records and archived scripts suffice."""
from layout import *
from labels import variants
from ballots import outcome,fields
from shuffle import repartition
from analysis import paired,np,pd
import gzip,time
STATS=fields+['wrong','correct','cap','tokens']
DIFF='passk vote gap lossw shared exclusive draw uniform lossc shuffled pooled C W H E majority plurality tie both new lost win_new loss_old gain drop'.split()
TEST=DIFF[:4]
rngseed=910231
B=50000
def manifest():
    x=lines(HOME/'data/manifest.jsonl')
    by={t:{v['id']:v for v in x if v['task']==t} for t in N}
    for t,z in by.items():
        assert len(z)==UNIQ[t]
        assert sorted(j for v in z.values() for j in v['idx'])==list(range(N[t]))
        assert len({v['cluster'] for v in z.values()})==dict(pop=10392,triv=9961,gsm=1319,bool=2938)[t]
    return by
def clusters(meta,t):
    a=np.empty(N[t],object)
    for v in meta[t].values():a[v['idx']]=v['cluster']
    return a
def controls(meta,t):
    # Keep each historical label rank fixed. Adding mention coverage changes only hits.
    src=VOTES/'analysis'
    with np.load(src/f'mention/q8-{t}.npz') as ext:
        masks={p:ext[p] for p in CONFIG['scale']['panels']}
    for uid,rows in map(json.loads,gzip.open(src/f'q8-{t}.jsonl.gz')):
        out=[]
        for i,groups in rows:
            record={}
            for p in masks:
                r=groups[p]
                mention=[[[int(masks[p][i,j,k]),v] for k,(h,v) in enumerate(run)] for j,run in enumerate(r)]
                record[p]=dict(exact=r,mention=mention)
            out.append((i,record))
        yield uid,out,None
def aggregate(g,k,b,cost,tag):
    assert len(g)%2==0 and all(len(u)==6 and all(len(v)==k for h,v in u) for u in g)
    z=np.empty((len(g),6,len(STATS)))
    for j in range(0,len(g),2):
        for a,values in enumerate(zip(g[j],g[j+1])):
            u,w,c=repartition(values,k,b)
            for h,(mask,rank) in enumerate(values):
                row=outcome(mask,rank,k)
                if cost is not None:
                    nt,cap=cost[j+h][a]
                    assert 0<=cap<1<<k and all(not (cap>>i&1) or r==-1 for i,r in enumerate(rank))
                    assert nt>=k
                    cap=cap.bit_count()/k;nt/=k
                else:cap=nt=np.nan
                z[j+h,a]=(*row,w,c,cap,nt)
            assert abs(z[j:j+2,a,3].mean()-u)<1.e-12
            if tag=='binary':assert abs(u-w)<1.e-12 and abs(u-c)<1.e-12
            if tag=='numeric':assert abs(u-c)<1.e-12
    return z
def read_unit(t,job,cf,Adata,meta):
    prior=(job=='earlier')
    if prior:src=controls(meta,t)
    else:
        dest=Adata/f'{job}-{t}.jsonl.gz'
        while '--wait' in sys.argv and not dest.exists():time.sleep(20)
        src=map(json.loads,gzip.open(dest))
    z={}
    for p in cf['panels']:
        for tag in variants(t)+(['mention'] if t in QA else []):
            z[p,tag]=np.full((N[t],len(cf['seeds']),6,len(STATS)),np.nan)
    seen=set()
    for uid,rows,costs in src:
        assert uid not in seen and [i for i,v in rows]==meta[t][uid]['idx']
        seen.add(uid)
        for i,r in rows:
            assert list(r)==list(cf['panels'])
            for p,b in cf['panels'].items():
                assert set(r[p])=={a for h,a in z if h==p}
                for tag,g in r[p].items():
                    assert len(g)==len(cf['seeds'])
                    z[p,tag][i]=aggregate(g,8,b,None if prior else costs[p],tag)
    assert seen==set(meta[t])
    for (p,tag),v in z.items():
        assert np.isfinite(v[...,:-2] if prior else v).all()
        if prior:
            if tag=='exact':
                ref=pd.read_csv(VOTES/'analysis/scores.csv').query("task==@t and panel==@p and model=='q8'")
                for j in (1,2):
                    q=ref.query("run==@j").set_index('arm').loc[POLICIES,fields]
                    np.testing.assert_allclose(q.values,v[:,j-1,:,:len(fields)].mean(0),atol=1e-10,rtol=0)
            if tag=='mention':
                q=pd.read_csv(VOTES/f'analysis/mention/q8-{t}.csv').query('panel==@p').set_index('arm')
                np.testing.assert_allclose(q.loc[POLICIES,['passk','vote','draw','uniform','wrong','correct']].values,
                    v.mean((0,1))[:,[0,1,2,3,-4,-3]],atol=1e-10,rtol=0)
        if tag=='mention':assert np.all(v[...,0:3]>=z[p,'exact'][...,0:3])
        if tag=='numeric':
            for n in ['passk','draw','E','cap','tokens']:
                s=STATS.index(n);assert np.array_equal(v[...,s],z[p,'lexical'][...,s])
        if tag=='binary':
            assert np.allclose(v[...,3],v[...,5],atol=1e-12)
        if not prior:assert np.all(v[...,-1]<=cf['cap'])
    return z
def unit_cache():
    return Path(os.environ.get('UNITS',HOME/'cache'))
def save_unit(job,t,cf,Adata=A):
    ensure();by=manifest()
    z=read_unit(t,job,cf,Adata,by)
    folder=unit_cache()
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f'{job}-{t}.npz';tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**{p+'_'+tag:a for (p,tag),a in z.items()});tmp.replace(path)
    print(job,t,'all',N[t],'source rows verified',flush=True)
def get_unit(job,t):
    path=unit_cache()/f'{job}-{t}.npz'
    while '--wait' in sys.argv and not path.exists():time.sleep(15)
    with np.load(path) as z:
        return {tuple(k.split('_')):v for k,v in z.items()}
def diffs(z):
    q=lambda n:z[...,STATS.index(n)]
    d=lambda x:x[:,:,1:]-x[:,:,:1]
    y,p,u=map(q,['vote','passk','uniform'])
    co=p[:,:,1:]*p[:,:,:1]
    sh=co*d(y)
    ex=y[:,:,1:]*(1-p[:,:,:1])-y[:,:,:1]*(1-p[:,:,1:])
    assert np.array_equal(sh+ex,d(y))
    v=[d(p),d(y),sh-ex,d(u-q('wrong')),sh,ex,d(q('draw')),d(u),d(u-q('correct')),d(q('wrong')),d(q('merge_bad')),
       *[d(q(k)) for k in ['C','W','H','E','majority','unique_win','tied_win']],co,p[:,:,1:]*(1-p[:,:,:1]),p[:,:,:1]*(1-p[:,:,1:]),
       y[:,:,1:]*(1-p[:,:,:1]),y[:,:,:1]*(1-p[:,:,1:]),d(y)>0,d(y)<0]
    assert len(v)==len(DIFF)
    return np.stack(v,axis=-1)
def save(name,rows,dest=A):
    dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(dest/f'{name}.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    for j in ['earlier',*CONFIG]:
        if j in sys.argv or not set(['earlier',*CONFIG]).intersection(sys.argv):
            cfg=CONFIG['scale'] if j=='earlier' else CONFIG[j]
            for t in cfg['tasks']:save_unit(j,t,cfg)
