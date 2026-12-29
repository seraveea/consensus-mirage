"""Independent validation by explicit subset enumeration, including empty ballots and ties."""
from collections import Counter
from itertools import combinations, product
from bridge import np,measure
def win(vals):
    c=Counter(l for l in vals if l>=0)
    if not c:return -1,0,False
    q=min(c,key=lambda l:(-c[l],l))
    return q,c[q],sum(v==c[q] for v in c.values())==1
def ref(x,first,right):
    def pool(rows,shuffle):
        p=Counter();s=Counter()
        def err(v):return v>=0 and v not in right
        masks=[range(first),range(first,8)]
        bags=[[r[i] for r in rows for i in mask if err(r[i])] for mask in masks]
        for r in rows:
            base=[v for v in r if v in right]
            if shuffle:
                sets=[list(combinations(bag,sum(err(r[i]) for i in mask))) for bag,mask in zip(bags,masks)]
                choices=[base+list(a+b) for a,b in product(*sets)]
            else:choices=[r]
            for ch in choices:
                w,_,strict=win(ch)
                if err(w):
                    p[w]+=1/len(choices)/len(rows)
                    if strict:s[w]+=1/len(choices)/len(rows)
        return p,s
    def dot(a,b):return sum(v*b[k] for k,v in a.items())
    out=np.zeros((6,16))
    for j,y in enumerate(x.transpose(1,0,2)):
        for z in [0,1]:
            w,n,ok=win(x[4*(1-z):4*(2-z),0].ravel())
            if not ok or w in right:w=-1
            y0=y[4*z:4*(z+1)]
            for a,b in [([0,1],[2,3]),([0,2],[1,3]),([0,3],[1,2])]:
                for t in [0,1]:
                    p,s=pool(y0[a],t);q,d=pool(y0[b],t)
                    allp=dot(p,q);lead=p[w]*q[w]
                    out[j,t:10:2]+=np.array([allp,lead,lead*(n<16),s[w]*d[w]*(n<16),allp*(w<0)])/6
        for a,b in combinations(range(4),2):
            for t in [0,1]:
                d=dot(pool(y[2*a:2*a+2],t)[0],pool(y[2*b:2*b+2],t)[0])
                out[j,13+t]+=d/6
                if a<2<=b:out[j,10+t]+=d/4
        out[j,12]=dot(pool(y[:4],1)[0],pool(y[4:],1)[0])
        pools=[[pool(y[[a,b]],1)[0] for a,b in combinations(range(i,i+4),2)] for i in (0,4)]
        out[j,15]=sum(dot(a,b) for a,b in product(*pools))/36
    return out
if __name__=='__main__':
    rng=np.random.default_rng(713403)
    right={1,5}
    x=rng.choice([-1,0,1,2,3,5,6,9],size=(14,8,6,8),p=[.46,.13,.1,.09,.05,.07,.04,.06]).astype(np.int16)
    x[0]=-1;x[1,:,:,:4]=2;x[1,:,:,4:]=1
    x[2,:,:,:4]=-1;x[2,::2,:,0]=0;x[3,:,:,:5]=5
    x[4,:,:,:6]=-1;x[4,:,:,-2:]=3
    x[5]=1
    x[6,:,:,:4]=-1;x[6,:,:,4:]=9
    h=(np.isin(x,list(right))@(2**np.arange(8))).astype(np.uint8)
    for first in [3,8]:
        got=measure(x,h,first); expected=np.array([ref(a,first,right) for a in x])
        np.testing.assert_allclose(got,expected,atol=1e-11,rtol=0)
        print(first,got.size,'max deviation',np.max(abs(got-expected)))
