"""Sensitivity of the switch estimate at Common on the two four-stream panels."""
from curves import setup,table,policies,np,B,write
def measure(y):
    p,c=policies(y,1.0)
    delta=p[:,:,1,1:].mean(2)-p[:,:,0,0]
    return np.column_stack([delta,delta.mean(1)]),c.mean(1)
def est(arm):
    data=[(n,x,np.random.default_rng(712861+i),pairs) for i,(n,x,rng,pairs) in enumerate(setup(arm))]
    original,c=measure(table(data,0))
    print(arm,c,original)
    boots=np.concatenate([measure(table(data,min(256,B-i)))[0] for i in range(0,B,256)])
    return original[0],boots,c[0]
if __name__=='__main__':
    v,b,c=zip(*(est(k) for k in ['low','high']))
    v=np.stack(v);b=np.stack(b,axis=1);s=b.std(0,ddof=1)
    crit=np.quantile((np.abs(b-v)/s).max((1,2)),.95)
    rows=[]
    for (i,j),x in np.ndenumerate(v):
        ci=crit*s[i,j]
        rows.append(dict(stream=['low','high'][i],setting=j if j<10 else 'mean',estimate=x,lo=x-ci,hi=x+ci,mean_target=c[i],draws=B,critical=crit))
        if j==10:print(rows[-1])
    write('fresh_switch.csv',rows)
