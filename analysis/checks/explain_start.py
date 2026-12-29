"""Separate the sampler effect under pooling from the signed cost of requiring agreement."""
from groups import *
data=[(n,x,np.random.default_rng(713141+i),pairs) for i,(n,x,rng,pairs) in enumerate(setup('qa'))]
blocks=[]
for b in [0]+[min(B-i,256) for i in range(0,B,256)]:
    y=table(data,b)
    r=y[:,:,:,1,...,0].sum(-1).min(-1)
    both=np.repeat(np.minimum(r[:,:,::2],r[:,:,1::2]),2,axis=2)
    common=both.mean(0,keepdims=True)
    out=[]
    for f in [both/r,both/r*.45/common]:
        p,c=policies(y,f)
        base=p[:,:,0,0]
        coord=p[:,:,0,1:].mean(-1)
        gate=p[:,:,1,1:].mean(-1)
        comp=np.stack([coord-base,gate-coord,gate-base],2)
        z=comp[:,1::2]-comp[:,::2]
        np.testing.assert_allclose(z[:,:,0]+z[:,:,1],z[:,:,2],atol=1e-12,rtol=0)
        out.append(np.concatenate([z,z.mean(1,keepdims=True)],axis=1))
    blocks.append(np.stack(out+[out[0]-out[1]],1).reshape(len(p),-1))
labs=[(m,target,what) for target in ['Joint','45','Change'] for m in MODELS+['All'] for what in ['dP','C1','switch']]
report('explain',labs,np.concatenate(blocks))
