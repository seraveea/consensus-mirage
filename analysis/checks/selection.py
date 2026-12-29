"""Question-cluster uncertainty for uniform retention vs. ranking under identical source targets."""
import csv
from curves import np, B, table, policies, setup, write, HERE, MODELS
ARMS=('qa','low','high')
KEYS=['initial','random_balanced','ranked','rank_effect']
def measure(y):
    # axes source, bootstrap, setting, sampler, {total,correct}
    u=y[:,:,:,1].sum(-2)
    n=u[...,0];hit=u[...,1];c=n.min(-1,keepdims=True)
    initial=hit.sum(0)/n.sum(0)
    uniform=(hit/n*c).sum(0)/c.sum(0)
    ranked=policies(y,1.)[0][:,:,1,:]/100
    def gain(x):
        d=100*(x[:,:,1:].mean(2)-x[:,:,0])
        return np.column_stack([d,d.mean(1)])
    a,b,d=map(gain,[initial,uniform,ranked])
    return np.stack([a,b,d,d-b],axis=-1)
def bootstrap(arm):
    # Same paired resampling weights across all settings and streams.
    data=[(n,x,np.random.default_rng(seed),pairs) for (n,x,_,pairs),seed in zip(setup(arm),[667201,667202])]
    values=[measure(table(data,0))]
    for i in range(0,B,256):
        values.append(measure(table(data,min(256,B-i))))
    print(arm,values[0][0,-1],flush=True)
    return np.concatenate(values)
if __name__=='__main__':
    draws=np.stack([bootstrap(a) for a in ARMS],axis=1)
    original=draws[0]
    with (HERE/'random_thinning.csv').open() as f:
        base=np.array([[float(row[k]) for k in KEYS] for row in csv.DictReader(f)]).reshape(3,10,4)
    np.testing.assert_allclose(base,original[:,:10],atol=1e-8)
    se=draws[1:].std(0,ddof=1)
    crit=np.quantile(np.max(abs(draws[1:]-original)/se,axis=(1,2,3)),.95)
    print('132 comparisons, multiplier',crit)
    rows=[]
    for (a,i,k),v in np.ndenumerate(original):
        w=crit*se[a,i,k]
        rows.append(dict(stream=ARMS[a],model=MODELS[i//2] if i<10 else 'mean',panel=['Mix','Chat'][i%2] if i<10 else 'all',metric=KEYS[k],estimate=v,lo=v-w,hi=v+w,draws=B,critical=crit))
    write('selection_ci.csv',rows)
    for key in KEYS:
        print(key,'exclude zero',sum(float(r['lo'])*float(r['hi'])>0 for r in rows if r['metric']==key and r['model']!='mean'))
