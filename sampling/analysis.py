"""Scores, fixed conditional groups and paired cluster inference. Units are fractions."""
from records import *
import pandas as pd
from statistics_full import summary,holm
TESTS=['Ours-IID_passk','Ours-Fixed_passk','Ours-ArQuota_passk','Ours-Q10_vote','Ours-STD_draw','GMix-GShape_passk']
N=50000
def save(name,rows,dest=A):
    df=pd.DataFrame(rows)
    df.to_csv(dest/(name+'.csv'),index=False,float_format='%.10g')
    return df
def qmeta(t,info):
    labels=[None]*ROWS[t]
    for uid,m in info.items():
        for i,src in zip(m['idx'],m['source_id']):
            labels[i]=(uid,m['cluster'],m['fresh'],1/len(m['idx']),m['variant'],src)
    return pd.DataFrame(labels,columns='id cluster fresh wt variant src'.split())
def make_groups(df,x):
    # Compute tertiles among unique prompts per model/source, then expand to original rows.
    uniq,ii,inv=np.unique(df.id.to_numpy(),return_index=True,return_inverse=True)
    inv=inv.reshape(-1)
    assert np.array_equal(x[ii][inv],x)
    q=np.argsort(x[ii,2],kind='stable')
    tr=np.zeros(len(q),int);tr[q]=np.arange(len(q))*3//len(q)
    w=df.wt.values;h=x[:,1]>0
    return dict(rows=np.ones(len(df)),unique=w,byID=1/df.groupby('src').src.transform('size').values,
                fresh=w*df.fresh.to_numpy(),word0=(df.variant==0).to_numpy(),word1=(df.variant==1).to_numpy(),
                positive=h,nonpositive=~h,few=tr[inv]==0,middle=tr[inv]==1,many=tr[inv]==2)
def paired(cols,cl,rng,N):
    _,ci=np.unique(cl,return_inverse=True)
    ci=ci.reshape(-1);k=int(ci.max())+1
    s=np.zeros((k,cols.shape[1]))
    np.add.at(s,ci,cols)
    out=np.empty((N+1,cols.shape[1]))
    out[0]=s.sum(0)
    for start in range(1,N+1,192):
        b=min(192,N+1-start)
        picks=rng.integers(0,k,(b,k))+k*np.arange(b)[:,None]
        weight=np.bincount(picks.ravel(),minlength=b*k).reshape(b,k)
        out[start:start+b]=weight@s
    return out
def means(z,w):
    # Use the same ordering as in the input manifest for each policy.
    return (w@z.reshape(len(w),-1)/w.sum()).reshape(z.shape[1:])
def collect(t,meta,scores,descriptive,counts):
    df=qmeta(t,meta)
    cols=[np.ones(len(df))]
    tags=[];denoms=[];stats=[]
    def add(m,scope,d,w=None):
        if w is not None:
            denom=len(cols);cols.append(w)
        else:denom=0
        for key,x in d.items():
            tags.append((m,scope,key));denoms.append(denom)
            cols.append(x if w is None else x*w)
            stats.append(len(cols)-1)
    for m in MODELS:
        print(t,m,'reconstructing',flush=True)
        z,x,x0=load(m,t,meta)
        at={a:z[:,i] for i,a in enumerate(NAMES)}
        def get(a,k):return at[a][:,COLS.index(k)]
        def gap(a,b,k):return get(a,k)-get(b,k)
        attrs=dict(model=m,task=t)
        same=(x[:,1]>0)==(x0[:,1]>0)
        groups=make_groups(df,x)
        for scope,weight in groups.items():
            w=weight.astype(float);ok=w>0
            tab=means(z,w)
            assert len(tab)==len(NAMES) and w.sum()>0
            for a,r in zip(NAMES,tab):
                scores.append(dict(**attrs,scope=scope,arm=a,**dict(zip(COLS,r))))
            d=gap('Ours','IID','passk')
            avg=lambda u:w@u/w.sum()
            desc=dict(**attrs,scope=scope,rows=int(ok.sum()),prompts=df.id[ok].nunique(),clusters=df.cluster[ok].nunique(),
                      high=avg(x[:,1]>0),predicted=avg(x[:,1]),expected=avg(x[:,2]),wins=avg(d>0),losses=avg(d<0),
                      changed_sign=avg(~same),delta_surplus=16*avg(gap('Ours','IID','draw'))-avg(d),
                      avg_j=4+6*avg(x[:,1]>0))
            descriptive.append(desc)
            if scope=='rows':
                counts.append(dict(**attrs,rows=len(df),unique=df.id.nunique(),clusters=df.cluster.nunique(),
                    switches=int(sum(~same)),n_paths=len(meta)*len(GEN)*16,source_records=len(df)*len(GEN)))
        primary={}
        base=['IID','Fixed','HP','STD','P1','Q6','Q10','Raised','Root','Tail','Branch','ArChat','ArMix','ArQuota',
              'LatChat','LatQuota','StrChat','StrQuota','Sorted','G4','G6','G10','GChat','GMix','Tuned','Adaptive']
        pairs=[('Ours',a) for a in base]+[('GMix','GShape'),('GMix','GChat'),('P1','Shape'),('GChat','STD'),('G10','Q10'),('Root','IID'),('Tail','IID'),('G10','G4'),('StrQuota','ArQuota'),('LatQuota','ArQuota'),('Sorted','StrQuota'),('Sorted','LatQuota')]
        for a,b in pairs:
            for k in ('passk','vote','draw'):
                primary[a+'-'+b+'_'+k]=gap(a,b,k)
        for k in ['strict','alt_pass','alt_draw','types','starts','cap']:
            for a,b in [('Ours','IID'),('GMix','GShape'),('Ours','ArQuota')]:
                primary[a+'-'+b+'_'+k]=gap(a,b,k)
        primary['Ours-Greedy_vote']=get('Ours','vote')-get('Greedy','draw')
        primary['Ours-Greedy_draw']=gap('Ours','Greedy','draw')
        primary['interaction']=gap('Ours','Root','passk')-gap('Tail','IID','passk')
        primary['start_effect']=.5*(gap('Root','IID','passk')+gap('Ours','Tail','passk'))
        primary['tail_effect']=.5*(gap('Tail','IID','passk')+gap('Ours','Root','passk'))
        primary['delta_surplus']=16*gap('Ours','IID','draw')-gap('Ours','IID','passk')
        # Resample the quota frequency with each set of prompt clusters.
        high=(x[:,1]>0).astype(float)
        primary['rate']=high
        for k in ('passk','draw','vote'):
            primary['target_'+k]=high*gap('G10','G4',k)
        add(m,'rows',primary)
        for scope in ('few','middle','many','positive','nonpositive','fresh'):
            keys=['Ours-IID_passk','Ours-ArQuota_passk','GMix-GShape_passk','G10-G4_draw','G10-G4_passk','Ours-Fixed_passk','Ours-Q10_vote','Ours-STD_draw','tail_effect','start_effect']
            add(m,scope,{a:primary[a] for a in keys},groups[scope].astype(float))
    print(t,'paired bootstrap',len(df),len(cols),flush=True)
    return (df.cluster.to_numpy(),np.column_stack(cols),tags,stats,denoms)
def calculate(t,b,rng,n):
    cl,arr,tags,sel,di=b
    assert np.isfinite(arr).all()
    z=paired(arr,cl,rng,n)
    out={}
    for (m,sc,key),ix,d in zip(tags,sel,di):
        assert z[:,d].min()>0
        out.setdefault((sc,t,m),{})[key]=z[:,ix]/z[:,d]
    for m in MODELS:
        a=out['rows',t,m]
        for k in ('passk','draw','vote'):
            a['lift_'+k]=a.pop('target_'+k)-a['rate']*a['G10-G4_'+k]
        out['few-many',t,m]={k:out['few',t,m][k]-out['many',t,m][k] for k in out['few',t,m]}
        out['positive-nonpositive',t,m]={k:out['positive',t,m][k]-out['nonpositive',t,m][k] for k in out['positive',t,m]}
    return out
def macro(points,fields,dest):
    f=pd.DataFrame(points);norm=['scope','task','model']+(['arm'] if 'arm' in f else [])
    blocks=[f]
    for d in [dict(model='all'),dict(task='both'),dict(model='all',task='both')]:
        a=f.groupby([k for k in norm if k not in d],sort=False,as_index=False).mean(numeric_only=True).assign(**d)
        if 'arm' not in f:
            for v in ('prompts','clusters','rows'):a[v]=np.nan
        blocks.append(a)
    return save(fields,pd.concat(blocks,ignore_index=True),dest)
def summarize(boot,tab,dest):
    def combine(reps):return {key:sum(r[key] for r in reps)/len(reps) for key in reps[0]}
    for scope in sorted(set(r[0] for r in boot)):
        for t in TASKS:boot[scope,t,'all']=combine([boot[scope,t,m] for m in MODELS])
        for m in MODELS+['all']:boot[scope,'both',m]=combine([boot[scope,t,m] for t in TASKS])
        boot[scope,'both','familyWeight']=combine([boot[scope,'both',m] for m in ['q8','q8','rl','l31']])
    rows=[]
    for (sc,t,m),d in boot.items():
        for k,y in d.items():
            s=summary(y)
            rows.append(dict(scope=sc,task=t,model=m,contrast=k,delta=s['delta'],lo=s['lo'],hi=s['hi'],p=s['two']))
    intervals=save('intervals',rows,dest)
    family=intervals.query("scope=='rows' and task=='both' and model=='all'").set_index('contrast').loc[TESTS].reset_index()
    check=tab.query("scope=='rows' and task=='both' and model=='all'").set_index('arm')
    for q in family.itertuples():
        pair,k=q.contrast.split('_');a,b=pair.split('-')
        assert np.isclose(check.loc[a,k]-check.loc[b,k],q.delta,atol=1e-12)
    family['holm']=holm(family.p.to_numpy())
    family['reject']=family.holm<=.05
    print(save('family',family,dest).to_string(index=False))
def main(wait=False,dest=A,n=N):
    scores=[];desc=[];counts=[];boot={}
    meta=check()
    rng=np.random.default_rng(81011)
    for t in TASKS:
        if wait:
            while not all((A/f'{m}-{t}.jsonl.gz').exists() for m in MODELS):time.sleep(12)
        boot.update(calculate(t,collect(t,meta[t],scores,desc,counts),rng,n))
    table=macro(scores,'scores',dest)
    macro(desc,'diagnostic',dest)
    save('coverage',counts,dest)
    summarize(boot,table,dest)
if __name__=='__main__':main('--wait' in sys.argv)
