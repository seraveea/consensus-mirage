"""Evaluate every fixed deterministic tie ordering of A/B/C/D for restricted MMLU.
Each priority is shared between samplers and runs. All candidate laws stay fixed.
"""
from build import ROOT, HERE, MODELS, Pool, np
import sys,itertools,csv
sys.path.insert(0,str(ROOT/'code'))
from option_laws import RANK,COUNTS,PEAK,laws,UNIFORM
orders=np.array(list(itertools.permutations(range(4))))
ranks=orders.argsort(1)
default=np.flatnonzero((ranks==RANK).all(1)).item()
choice=np.eye(4)[np.where(PEAK[:,None,:],ranks[None],99).argmin(2)]
basis=np.column_stack((choice.reshape(len(PEAK),-1),UNIFORM,COUNTS*(COUNTS-1)/56))
names=[''.join('ABCD'[j] for j in row) for row in orders]+['uniform']
def model(m):
    with np.load(ROOT/'analysis'/('mc'+m+'.npz')) as f:
        p=f['p'];p=p/p.sum(1,keepdims=True);idx=f['index'];gold=f['gold']
    stats=np.stack([laws(row)@basis for row in p])[idx]
    pr=p[idx];n=len(gold)
    ix=np.arange(n)
    r=np.argsort(-pr,axis=1,kind='stable')
    lead,second=r[:,0],r[:,1]
    v=np.take_along_axis(pr,r,1)
    mask=(lead!=gold)&(v[:,0]<.5)&(v[:,0]>v[:,1])&(v[:,1]>v[:,2])&(v[:,0]-v[:,1]<.10)
    wrong=np.arange(4)!=gold[:,None]
    inside=(stats[:,:,-4:]*wrong[:,None,:]).sum(2)
    di=inside[:,1:].mean(1)-inside[:,0]
    q=stats[:,:,:-4].reshape(n,6,25,4)
    j=(q**2*wrong[:,None,None,:]).sum(3)
    right=(q**2).sum(3)-j
    pi=right.sum(0)/(right.sum(0)+j.sum(0))
    dj=j[:,1:].mean(1)-j[:,0]
    rev=(di[:,None]<-1.e-12)&(dj < -1.e-12)
    base=rev[:,default]&mask
    z=mask&(second==gold)
    prior=(ranks[:,second]<ranks[:,lead]).T
    swapped=ranks[default][None,:].repeat(n,axis=0)
    swapped[ix,lead],swapped[ix,second]=RANK[second],RANK[lead]
    alt=(swapped[:,None,:]==ranks).all(2).argmax(1)
    changed=rev[ix,alt]
    rows=[]
    for i,name in enumerate(names):
        good=z&prior[:,i] if i<24 else np.zeros(n,bool)
        rows.append(dict(model=m,order=name,default=int(i==default),n=int(mask.sum()),
                   rev=int((mask&rev[:,i]).sum()),gold_second=int(z.sum()),gold_second_priority=int(good.sum()),
                   rev_gold_priority=int((good&rev[:,i]).sum()),rev_wrong_priority=int((z&~good&rev[:,i]).sum()),
                   rev_gold_not_second=int((mask&~z&rev[:,i]).sum()),
                   deltaJ_pp=100*dj[:,i].mean(),deltaPi_pp=100*(pi[1:,i].mean()-pi[0,i])))
    rev_any=rev[:,:24].any(1)
    flip=dict(model=m,n=mask.sum(),base_reversed=base.sum(),remained_reversed_after_swap=(changed&base).sum(),
              became_reversed_after_swap=(changed&~base&mask).sum(),ever_reversed=(mask&rev_any).sum(),
              always_reversed=(mask&rev[:,:24].all(1)).sum(),uniform_reversed=(mask&rev[:,-1]).sum(),
              strict_positive_dJ_after_swap=(base&(dj[ix,alt]>1e-12)).sum())
    return rows,flip
def write(file,rows):
    with open(HERE/file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with Pool(3) as pool:res=pool.map(model,MODELS)
    allrows=sum([r[0] for r in res],[])
    write('priority_by_model.csv',allrows)
    write('swap.csv',[r[1] for r in res])
    combined=[]
    for i,n in enumerate(names):
        group=allrows[i::len(names)]
        d=group[0].copy();d['model']='all'
        for k in list(d)[3:]:
            d[k]=sum(u[k] for u in group)
            if k.startswith('delta'):d[k]/=len(group)
        combined.append(d)
    write('priority_all.csv',combined)
    assert combined[default]['rev']==91 and combined[default]['n']==1751
    assert combined[default]['gold_second_priority']==249 and combined[-1]['rev']==0
    print('Default',names[default],combined[default])
    for k in ['rev','rev_wrong_priority','rev_gold_not_second','deltaJ_pp','deltaPi_pp']:
        a=[u[k] for u in combined[:-1]];print(k,min(a),max(a),sum(a))
