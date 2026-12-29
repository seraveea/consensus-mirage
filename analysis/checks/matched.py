"""Match both starts on each dataset and model, leaving the original ranking protocol intact."""
from groups import *
if __name__=='__main__':
    values=[];labs=[]
    for arm in ['qa','low','high']:
        data=[(n,x,np.random.default_rng(713121+i),pairs) for i,(n,x,rng,pairs) in enumerate(setup(arm))]
        blobs=[]
        for b in [0]+[min(B-i,256) for i in range(0,B,256)]:
            y=table(data,b)
            rates=y[:,:,:,1,...,0].sum(-1).min(-1)
            both=np.repeat(np.minimum(rates[:,:,::2],rates[:,:,1::2]),2,axis=2)
            effects=[]
            for target in (rates,both):
                p,c=policies(y,target/rates)
                z=p[:,:,1,1:]-p[:,:,0,0,None]
                m=z[:,::2].mean((1,2));a=z[:,1::2].mean((1,2))
                effects.append(np.stack([a,m,a-m],-1))
                if b==0:print(arm,c[:,1::2].mean(),c[:,::2].mean(),effects[-1],flush=True)
            blobs.append(np.column_stack([effects[1],effects[0][:,2]-effects[1][:,2]]))
        values.append(np.concatenate(blobs))
        for what in ['Chat','Mix','Chat-Mix','original_gap_minus_matched_gap']:
            labs.append((arm,'shared_by_start',what))
    report('matched',labs,np.column_stack(values))
