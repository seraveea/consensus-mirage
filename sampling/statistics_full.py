"""Regenerate headline and diagnostic statistics from deidentified score records."""
from outcomes import *
import pandas as pd
N=50000
def save(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(A/(name+'.csv'),index=False,float_format='%.10g')
    return df
def holm(p):
    p=np.array(p);idx=np.argsort(p);out=np.zeros_like(p)
    out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return out
def summary(a):
    d=a[0]
    lo,hi=np.quantile(a[1:],[.025,.975])
    dev=a[1:]-d
    def tail(v):return ((dev>=v-1e-12).sum()+1)/len(a)
    return dict(delta=d,lo=lo,hi=hi,two=((np.abs(dev)>=abs(d)-1e-12).sum()+1)/len(a),up=tail(d),margin=tail(d+.01))
def paired(x,cl,w,orders,rng,n):
    # x has one row per source record. Collapse numerators and denominators by component.
    _,ci=np.unique(cl,return_inverse=True)
    k=ci.max()+1
    sums=np.zeros((k,x.shape[1]+1))
    np.add.at(sums,ci,np.column_stack((x*w[:,None],w)))
    res=np.empty((n+1,x.shape[1]+len(orders)))
    for start in range(0,n+1,160):
        size=min(160,n+1-start)
        b=size-int(start==0)
        index=rng.integers(0,k,(b,k))+k*np.arange(b)[:,None]
        count=np.bincount(index.ravel(),minlength=b*k).reshape(b,k)
        if start==0:count=np.vstack([np.ones((1,k)),count])
        values=count@sums
        denom=values[:,-1:]
        out=res[start:start+size]
        out[:,:x.shape[1]]=values[:,:-1]/denom
        for j,(perm,diff) in enumerate(orders):
            mass=count[:,ci[perm]]*w[perm]
            accept=np.minimum(mass,np.maximum(0,denom/2-mass.cumsum(1)+mass))
            out[:,x.shape[1]+j]=((accept-.5*mass)@diff[perm])/denom[:,0]
    return res
def metadata(t,items):
    a=[None]*ROWS[t]
    for r in items.values():
        for idx,src in zip(r['idx'],r['source_id']):a[idx]=[r['id'],r['cluster'],r['fresh'],r['cohort'],1/len(r['idx']),r['historical'],r['variant'],src]
    return pd.DataFrame(a,columns=['id','cluster','fresh','cohort','weight','history','variant','src'])
def run(tasks,quick=False):
    records=manifest()
    rng=np.random.default_rng(40312)
    pts=[];diagnostics=[];contrasts=[];gains=[];composition=[]
    both={}
    groups=[]
    for t in tasks:
        fact=t!='gsm'
        arms=FACT if fact else MATH
        df=metadata(t,records[t])
        arrays={m:model(m,t,records[t]) for m in MODELS}
        if t=='pop':
            stratum=json.load(open(R/'data/strata.json'))
            for tag in ['low','mid','high','ambiguous','unmapped']:
                use=df.id.map(stratum)==tag
                for m in MODELS+['all']:
                    outputs=arrays[m][1][use] if m!='all' else sum(x[1][use] for x in arrays.values())/len(MODELS)
                    for a,rates in zip(arms,outputs.mean(0)):
                        groups.append(dict(group=tag,model=m,arm=a,rows=use.sum(),prompts=df[use].id.nunique(),
                                           **dict(zip(METRICS,rates))))
            save('popularity',groups)
        subsets={'rows':np.ones(len(df),bool)}
        if fact:
            subsets.update(unique=df.weight>0,fresh=df.fresh==1,**{c:df.cohort==c for c in 'ABC'},
                           strictID=(df.fresh==1)&(~df.src.isin(df.src[df.fresh==0])),sourceID=df.weight>0,
                           outside=(df.fresh==0)&(df.cohort=='-'),single=df.weight==1,repeated=df.weight<1,
                           wording0=df.variant==0,wording1=df.variant==1)
        for scope,include in subsets.items():
            selected=df[include]
            if not len(selected):continue
            print(t,scope,len(selected),flush=True)
            w=np.ones(len(selected)) if scope=='rows' else selected.weight.values
            if scope=='sourceID':w=1/selected.groupby('src').src.transform('size').values
            strata=dict(scope=scope,task=t)
            composition.append(dict(**strata,rows=len(selected),prompts=selected.id.nunique(),clusters=selected.cluster.nunique(),historical_rows=selected.history.sum()))
            features={m:a[0][include] for m,a in arrays.items()}
            data={m:a[1][include] for m,a in arrays.items()}
            order=[]
            columns=[]
            tags=[]
            def avg(x):return np.average(x,axis=0,weights=w)
            for m in MODELS:
                info=dict(**strata,model=m)
                x=data[m];f=features[m]
                def get(arm,v):return x[:,arms.index(arm),METRICS.index(v)]
                mm=avg(x)
                for a,v in zip(arms,mm):pts.append(dict(**info,arm=a,**dict(zip(METRICS,v))))
                high=(f[:,1]>0).astype(float)
                h,l=('Q10','Q4') if fact else ('Q5','Q2')
                d=get('P1','passk')-get('STD','passk')
                perm=np.lexsort((selected.index.values,-f[:,0]))
                v=w[perm]
                top=np.minimum(v,np.maximum(0,w.sum()/2-v.cumsum()+v))
                route=(top-.5*v)@d[perm]/w.sum()
                diag=dict(**info,rate=avg(high),quota=(4+6*avg(high) if fact else 2+3*avg(high)),route50=route,
                          admitted=avg(f[:,2]),mixed=avg(f[:,3]>0),wins=avg(d>0),losses=avg(d<0))
                if fact:
                    gate=get('Gate','passk')-get('STD','passk')
                    diag['probe_lift']=avg((f[:,2]-avg(f[:,2]))*gate)
                dd={}
                for metric in ['draw','passk','vote']:
                    gd=get(h,metric)-get(l,metric)
                    for a,b in ([('P1','Shape'),('P1','STD'),('P1','Fixed'),('Raised','P1'),('Raised','STD'),('Raised','Fixed'),('Raised','Base1'),('Fixed','STD'),('Fixed','P1'),('Shape','STD'),('Raised',h),('Raised',l)]+
                        ([('Fixed','HP'),('P1','HP'),('Raised','HP'),('Raised','Q6'),('Raised','Tuned'),('P1','Tuned'),('Adaptive','P1')] if fact else [('Raised','Q3')])):
                        dd[a+'-'+b+'_'+metric]=get(a,metric)-get(b,metric)
                    if metric!='passk':
                        for arm in ('STD','P1','Fixed','Raised'):
                            dd[arm+'-Greedy_'+metric]=get(arm,metric)-get('Greedy','draw')
                    diag['lift_'+metric]=avg((high-avg(high))*gd)
                    dd['effect_'+metric]=gd;dd['used_'+metric]=high*gd
                    y=get('Base1',metric)-get('STD',metric)
                    for tag,mask in [('high',high),('low',1-high)]:
                        diag[tag+'_'+metric]=avg(y*mask)/avg(mask) if avg(mask) else np.nan
                for metric in ['strict','alt_draw','alt_pass','first','cap','format_err']:
                    for a,b in [('P1','Shape'),('Raised','P1'),('Fixed','STD'),('P1','STD')]:
                        dd[a+'-'+b+'_'+metric]=get(a,metric)-get(b,metric)
                dd['rate']=high
                tags.extend((m,k) for k in dd)
                columns.extend(dd.values())
                order.append((perm,d))
                diagnostics.append(diag)
            if scope not in ('rows','fresh','strictID'):continue
            tags.extend((m,'route50') for m in MODELS)
            b=0 if quick else N
            if scope=='strictID' and t=='pop':
                for m in MODELS:both[m,t,scope]=both[m,t,'fresh']
                continue
            res=paired(np.column_stack(columns),selected.cluster.values,w,order,rng if scope!='strictID' else np.random.default_rng(40313),b)
            for m in MODELS:
                q={s:res[:,i] for i,(modelid,s) in enumerate(tags) if modelid==m}
                for metric in ('passk','draw','vote'):
                    q['lift_'+metric]=q.pop('used_'+metric)-q.pop('effect_'+metric)*q['rate']
                both[m,t,scope]=q
                diag=next(r for r in diagnostics if r['model']==m and r['scope']==scope and r['task']==t)
                for name in ['route50','lift_passk','lift_draw','lift_vote']:
                    assert np.isclose(diag[name],q[name][0])
    def macro(name,rows,by):
        df=pd.DataFrame(rows)
        g=[df]
        for groups,labels in [(['model'],dict(model='all')),(['task'],dict(task='both')),(['task','model'],dict(task='both',model='all'))]:
            if 'task' in groups and len(tasks)==1:continue
            sub=df[(df.task!='gsm') if 'task' in groups else df.index>=0]
            g.append(sub.groupby([x for x in by if x not in groups],as_index=False,sort=False).mean(numeric_only=True).assign(**labels))
        return save(name,pd.concat(g,ignore_index=True))
    macro('summary',pts,['scope','model','task','arm'])
    macro('diagnostic',diagnostics,['scope','model','task'])
    save('composition',composition)
    if quick:return
    def collapse(g):return {key:sum(x[key] for x in g)/len(g) for key in g[0]}
    for scope in ('rows','fresh','strictID'):
        for t in tasks:
            if (MODELS[0],t,scope) not in both:continue
            both['all',t,scope]=collapse([both[m,t,scope] for m in MODELS])
        if 'triv' in tasks and 'pop' in tasks:
            for m in MODELS+['all']:
                both[m,'both',scope]=collapse([both[m,t,scope] for t in ['pop','triv']])
            both['equalFamilies','both',scope]=collapse([both[m,'both',scope] for m in ['q8','q8','rl','l31']])
    for (m,t,scope),g in both.items():
        for name,y in g.items():
            contrasts.append(dict(scope=scope,model=m,task=t,contrast=name,**summary(y)))
    results=save('intervals',contrasts)
    if 'triv' not in tasks:return
    tests=[]
    for scope in ('rows','fresh'):
        x=results.query("scope==@scope and model=='all' and task=='both'").set_index('contrast')
        identity=x.loc['P1-Shape_passk']
        p=x.loc['Raised-P1_passk']
        d=x.loc['Raised-P1_draw']
        tests.extend([dict(scope=scope,test='P1-Shape',p=identity.two,p_draw=None,p_noninf=None),
                      dict(scope=scope,test='Raised-P1',p=max(p.margin,d.up),p_draw=d.up,p_noninf=p.margin)])
    adj=holm([x['p'] for x in tests])
    for r,a in zip(tests,adj):r.update(holm=a,reject=int(a<=.05))
    print(save('family',tests).to_string(index=False))
if __name__=='__main__':
    todo=TASKS if '--factual' not in sys.argv else TASKS[:2]
    run(todo,'--quick' in sys.argv)
