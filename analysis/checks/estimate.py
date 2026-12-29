from groups import *
from build import CACHE,SOURCES
def raw(s):
    return np.load(CACHE/f'n_{s}.npy'),np.concatenate([np.load(CACHE/f'bridge_{m}_{s}.npy') for m in MODELS],1)
def effects(z):
    a=z[:,:,1:].mean(2)-z[:,:,0]
    return np.concatenate([a,z[:,:,0,[0,1,10,11,12,15]]],-1)
def main():
    samples=[raw(s) for s in SOURCES]
    p=sum(z.sum(0)/n.sum() for n,z in samples)/2
    old=list(csv.DictReader(open(HERE.parent/'cross/per_rule.csv')))
    names=[m+'_'+s for m in MODELS for s in ['Mix','Chat']]
    checks=list(csv.DictReader(open(HERE/'split_modes.csv')))
    q=100*effects(p[None])[0]
    with open(DEST/'bridge_raw.csv','w') as f:
        w=csv.writer(f);w.writerow(['setting','rule','all0','all1','lead0','lead1','low0','low1','strict0','strict1','no0','no1','cross16','cross16_adj','cross16_four','cross24','cross24_adj','cross16_allpairings'])
        for j in range(10):
            for i in range(6):
                r=old[j*6+i]
                np.testing.assert_allclose(p[j,i,13:15],[float(r[k]) for k in ['observed_cross','independent']],rtol=0,atol=1.e-10)
                w.writerow([names[j],r['rule'],*p[j,i]])
            r=next(r for r in checks if r['stratum']=='low' and r['model']+'_'+r['panel']==names[j])
            np.testing.assert_allclose(q[j,[4,6]],[float(r[k]) for k in ['total_mode','both_strict']],rtol=0,atol=1.e-10)
    print('Replicated all 120 cross-pool means and all 20 low-leader contrasts. Means',q.mean(0),flush=True)
    u=np.zeros((B+1,*q.shape));u[0]=q
    for sid,(n,z) in enumerate(samples):
        a=np.ascontiguousarray(effects(z).reshape(len(n),-1)); k=len(n)
        rng=np.random.default_rng(713201+sid)
        for i in range(0,B,256):
            b=min(B-i,256)
            ix=rng.integers(0,k,(b,k),dtype=np.int32)+np.arange(b,dtype=np.int32)[:,None]*k
            w=np.bincount(ix.ravel(),minlength=b*k).reshape(b,k).astype(float)
            u[1+i:1+i+b]+=50*((w@a)/(w@n)[:,None]).reshape(b,*q.shape)
    u=np.concatenate([u,u[:,::2].mean(1,keepdims=True),u[:,1::2].mean(1,keepdims=True),u.mean(1,keepdims=True)],1)
    names+=['Mix','Chat','All']
    def publish(stem,vals):
        labs=[];cols=[]
        for k,x in vals.items():
            for j,name in enumerate(names):
                labs.append((name,'bridge',k));cols.append(x[:,j])
            print(stem,k,x[0,-1],flush=True)
        report(stem,labs,np.array(cols).T)
    a,b,c,d,e,f,g,h,i,j,k,l,m,orig,old2,balanced,a0,b0,k0,l0,m0,z0=u.transpose(2,0,1)
    tab={};share={}
    for key,x,y in [('all',a,b),('leader',c,d),('other_with_leader',a-c-i,b-d-j),('no_leader',i,j),('low',e,f),('strict_low',g,h),('tie_low',e-g,f-h),('upper',c-e,d-f)]:
        for label,v in [('before',x),('after',y),('drop',x-y)]:tab[key+'_'+label]=v
        if key!='all':
            assert np.min(a-b)>0
            share[key]=100*(x-y)/(a-b)
    assert np.min(e-f)>0
    share.update(strict_in_low=100*(g-h)/(e-f),removed=100*(a-b)/a)
    tab['iid_after_minus_before']=b0-a0
    publish('bridge',tab);publish('shares',share)
    # Compare the leader share against each stratum's starting contribution.
    assert np.min(a-c)>0 and np.min(c)>0 and np.min(e)>0
    publish('relative',dict(before_share=100*c/a,after_share=100*d/b,drop_minus_before=100*((c-d)/(a-b)-c/a),
                            leader_removed=100*(c-d)/c,rest_removed=100*((a-c)-(b-d))/(a-c),
                            relative_gap=100*((c-d)/c-((a-c)-(b-d))/(a-c)),low_removed=100*(e-f)/e))
    publish('pool_size',dict(before=k,two=l,two_balanced=balanced,four=m,two_minus_four=l-m,balanced_minus_four=balanced-m,
                       iid_two_minus_before=l0-k0,iid_four_minus_before=m0-k0,iid_balanced_minus_before=z0-k0))
if __name__=='__main__':main()
