"""Switching systems at matched answer rates: coordinated agreement versus IID pooling."""
from curves import setup,write,table,policies,np,B,RATES
def measure(y):
    vals=[]
    for f in RATES:
        p,c=policies(y,f)
        delta=p[:,:,1,1:].mean(2)-p[:,:,0,0]
        vals.append(np.column_stack([delta,delta.mean(1)]))
    return np.stack(vals,axis=1)
if __name__=='__main__':
    data=[(n,x,np.random.default_rng(712851+i),pairs) for i,(n,x,rng,pairs) in enumerate(setup('qa'))]
    original=measure(table(data,0))[0]
    print('Six averages',original[:,-1])
    boots=np.concatenate([measure(table(data,min(256,B-i))) for i in range(0,B,256)])
    se=boots.std(0,ddof=1)
    c=np.quantile(np.max(abs(boots-original)/se,axis=(1,2)),.95)
    rows=[]
    for (i,j),v in np.ndenumerate(original):
        w=c*se[i,j]
        rows.append(dict(frac=RATES[i],setting=j if j<10 else 'mean',pp=v,lo=v-w,hi=v+w,draws=B,critical=c))
        if j==10:print(rows[-1])
    write("switch.csv",rows)
