"""Separate target and threshold policy by comparing four QA operating points."""
from groups import *
data=[(n,x,np.random.default_rng(713131+i),pairs) for i,(n,x,rng,pairs) in enumerate(setup('qa'))]
blocks=[]
for b in [0]+[min(B-i,256) for i in range(0,B,256)]:
    y=table(data,b);u=y.mean(0,keepdims=True)
    r=y[:,:,:,1,...,0].sum(-1).min(-1)
    both=np.repeat(np.minimum(r[:,:,::2],r[:,:,1::2]),2,axis=2)
    common=both.mean(0,keepdims=True)
    assert common.min()>.45
    vals=[]
    for z,f in [(y,both/r),(u,common/u[:,:,:,1,...,0].sum(-1).min(-1)),(u,None),(y,both/r*.45/common)]:
        p,c=policies(z,f) if f is not None else policies(z,fixed=.45)
        x=p[:,:,1,1:]-p[:,:,0,0,None]
        m=x[:,::2].mean((1,2));a=x[:,1::2].mean((1,2))
        vals.append(np.stack([a,m,a-m],-1))
        if b==0:print(c,vals[-1],flush=True)
    a,b1,c,d=vals
    blocks.append(np.column_stack(vals+[a-d,b1-c,a-b1,d-c]))
labs=[('qa',label,what) for label in ('high','high_blind','45_blind','45_proportional','rate_by_source','rate_blind','threshold_high','threshold_45') for what in ('Chat','Mix','Chat-Mix')]
report('targets',labs,np.concatenate(blocks))
