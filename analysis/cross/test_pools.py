"""Enumerate all valid subsets of vote indices on synthetic pools as a reference."""
from pools import np,measure
from collections import Counter
from itertools import combinations,product
from math import comb
def top(x,good):
    counts=Counter(t for t in x if t>=0)
    if not counts:return -1
    v=max(counts,key=lambda t:(counts[t],-t))
    return v if v not in good else -1
def reference(x,good,k):
    pools=[]
    for a,b in x.reshape(4,2,8):
        locked=[[z for z in side if z<0 or z in good] for side in (a,b)]
        options=[]
        for l,r in [(0,k),(k,8)]:
            parts=[[z for z in side[l:r] if z>=0 and z not in good] for side in (a,b)]
            union=sum(parts,[])
            options.append([([z for i,z in enumerate(union) if i in sel],[z for i,z in enumerate(union) if i not in sel]) for sel in combinations(range(len(union)),len(parts[0]))])
        freq=Counter();both=0;n=0
        for c,d in product(*options):
            m,t=(top(locked[i]+c[i]+d[i],good) for i in range(2))
            freq.update([m,t]);both+=m==t and m>=0;n+=1
        pools.append((both/n,{t:v/(2*n) for t,v in freq.items() if t>=0}))
    w=[top(z,good) for z in x]
    same=sum(int(w[i]==w[i+1] and w[i]>=0) for i in range(0,8,2))
    pre=sum(int(w[i]==w[j] and w[i]>=0) for i,j in combinations(range(8),2))
    cross=sum(sum(a[t]*b.get(t,0) for t in a) for (_,a),(_,b) in combinations(pools,2))
    return same/4,sum(p[0] for p in pools)/4,(pre-same)/24,cross/6
rng=np.random.default_rng(8215)
for k in (3,8):
    x=rng.integers(-1,8,size=(10,8,6,8),dtype=np.int16)
    x[0,:,:,:]=np.array([1,1,1,1,2,2,2,0])
    x[1,:,:,:]=-1
    x[2,:,:,:]=rng.integers(0,5,size=(8,6,8))
    h=np.zeros(x.shape[:-1],np.uint8)
    y=[]
    for i in range(len(x)):
        good=({0} if i==0 else set() if i==2 else {0,1,3,6})
        h[i]=(np.isin(x[i],list(good))*(1<<np.arange(8))).sum(-1)
        y.append([reference(x[i,:,z],good,k) for z in range(6)])
    v=measure(x,h,k)
    np.testing.assert_allclose(v,y,atol=1e-12,rtol=0)
    print('Passed 60 cases. First-source slots:',k)
    if k==8:
        np.testing.assert_allclose(v[0,0,1],comb(8,4)*comb(6,3)/comb(14,7))
        print('4:3:1 test',v[0,0])
