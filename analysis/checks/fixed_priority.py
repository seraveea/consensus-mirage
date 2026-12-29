"""Privileged exact-match sensitivity, fixed global priority for the marked class."""
from build import *
from curves import policies
import csv
def one(m):
    lib=ct.CDLL(str(HERE/'libvotes.so'))
    lib.hist.argtypes=[ct.c_int]*2+[ct.c_void_p]*4;lib.hist.restype=None
    rec=[]
    for s in SOURCES:
        d=np.load(CACHE/f'votes_qa_{m}_{s}.npz')
        x,h=d['x'],d['h'];n=x.shape[1];cl=np.zeros(n,dtype=np.int32)
        hit=(h[...,None]>>np.arange(8)&1)>0
        z=np.zeros((3,2,2,6,16,2),np.float32)
        for k,rank in enumerate([None,0,4095]):
            # Use 0 and 4095 outside all observed wrong label ranks, preserving all other orders.
            assert x.max()<4094
            y=x if rank is None else np.ascontiguousarray(np.where(hit,rank,np.where(x>=0,x+1,-1)),dtype=np.int16)
            for j in (0,1):lib.hist(8,n,y[j].ctypes.data,h[j].ctypes.data,cl.ctypes.data,z[k,j].ctypes.data)
        rec.append(z.astype(float)/(28*n))
    return np.stack(rec)
a=np.concatenate([one(m) for m in MODELS],axis=2)
r=a[:,:,:,1,:,:,0].sum(-1).min(-1)
common=r.min(1)
rows=[]
for j,mode in enumerate(['original','first','last']):
    y=a[:,j,None]
    J=(y[:,0,:,1,:,:,0]-y[:,0,:,1,:,:,1]).sum(-1).mean(0)*100
    for target,rate in [('own',r[:,j]),('shared',common)]:
        v,c=policies(y,(rate/r[:,j])[:,None,:]);p,g=v[0,:,0],v[0,:,1]
        print(mode,target,c.mean(),(g[:,1:]-p[:,0,None]).mean(),(g[:,1:]-p[:,1:]).mean(),(J[:,1:]-J[:,0,None]).mean())
        for i in range(10):
            rows.append(dict(priority=mode,target=target,setting=MODELS[i//2]+['_Mix','_Chat'][i%2],coverage=c[0,i],dJ=J[i,1:].mean()-J[i,0],cost=(g[i,1:]-p[i,1:]).mean(),switch=g[i,1:].mean()-p[i,0]))
with open(HERE.parent/'results/fixed_priority.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
