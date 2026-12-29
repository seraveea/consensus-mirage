from pools import process,Pool,np,HERE,SOURCES,MODELS,csv,os
def data(arm,t):
    sets=[np.load(HERE/f'{arm}_{t}_{m}.npz') for m in MODELS]
    for d in sets:np.testing.assert_array_equal(d['n'],sets[0]['n'])
    return sets[0]['n'],np.concatenate([d['z'] for d in sets],axis=1)
def calc(z):
    a,b,c,d=(z[:,1:].mean(1)-z[:,0]).T
    return np.stack([c,d,c-d,z[:,0,3]-z[:,0,2]],-1)
if __name__=='__main__':
    arms=['low','high']
    if not os.environ.get('REUSE_POOLS'):
        with Pool(4) as p:p.map(process,[(t,m,a) for a in arms for t in SOURCES for m in MODELS])
    B=50000;boots=[];values=[];raw=[]
    for arm in arms:
        src=[data(arm,t) for t in SOURCES]
        point=sum(z.sum(0)/n.sum() for n,z in src)/2
        for i,x in enumerate(point):
            for j,e in enumerate(x):
                raw.append([arm,MODELS[i//2],['Mix','Chat'][i%2],j,*e,(e[0]+2*e[2])/3])
        est=100*calc(point)
        print(arm,est.mean(0))
        values.append(np.vstack([est,est.mean(0)]))
        res=[]
        for (n,z),seed in zip(src,[712871,712872]):
            a=calc(z.reshape(-1,6,4)).reshape(len(n),-1)
            rng=np.random.default_rng(seed)
            y=np.column_stack([n,a])
            blocks=[]
            for i in range(0,B,256):
                k=len(n);r=min(B-i,256)
                ix=rng.integers(0,k,(r,k),dtype=np.int32)+np.arange(r,dtype=np.int32)[:,None]*k
                s=np.bincount(ix.ravel(),minlength=r*k).reshape(r,k)@y
                blocks.append(s[:,1:]/s[:,:1])
            res.append(np.concatenate(blocks))
        v=50*(res[0]+res[1]).reshape(B,10,4)
        boots.append(np.concatenate([v,v.mean(1,keepdims=True)],axis=1))
    with open(HERE/'fresh_per_rule.csv','w') as f:
        w=csv.writer(f);w.writerow(['stream','model','start','rule','pair','same','pre','post','all']);w.writerows(raw)
    metrics=['before','after','drop','iid_change']
    est=np.stack(values);v=np.stack(boots,axis=1);se=v.std(0,ddof=1)
    crit=np.quantile((abs(v-est)/se).max((1,2,3)),.95)
    with open(HERE/'fresh_pool.csv','w') as f:
        w=csv.writer(f);w.writerow(['stream','model','start','metric','pp','lo','hi','draws','critical'])
        for (k,i,j),e in np.ndenumerate(est):
            h=crit*se[k,i,j]
            w.writerow([arms[k],MODELS[i//2] if i<10 else 'mean',['Mix','Chat'][i%2] if i<10 else 'all',metrics[j],e,e-h,e+h,B,crit])
            if i==10:print(arms[k],metrics[j],e,e-h,e+h,crit)
