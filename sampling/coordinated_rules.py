"""Full short-answer runner. Keep the source law and randomize within equal-mass strata.
Slot IDs are local to a request. Cache rows are shared only for identical token histories.
"""
from root import *
from policy import source_plan
import gzip,fcntl,gc,hashlib
K=16
ARMS=['IID','Root','Tail','G4','G10','G6','GChat','GMix','GShape','ArChat','ArMix','ArQuota','Branch','LatChat','LatQuota','StrChat','StrQuota','Sorted']
A=len(ARMS)
def num(a):return ARMS.index(a)
def gpu(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
def index_inside(group):
    # Groups are only local to this depth. Return each slot's group size and stable position.
    ix=np.argsort(group,kind='stable')
    first,cnt=np.unique(group[ix],return_index=True,return_counts=True)[1:]
    rank=np.empty_like(ix);n=rank.copy()
    rank[ix]=np.arange(len(ix))-np.repeat(first,cnt)
    n[ix]=np.repeat(cnt,cnt)
    return rank,n
def jitter(groups,u,v):
    # Independent of jitters. A uniform cyclic permutation makes each named slot marginally uniform.
    rank,n=index_inside(groups)
    start=np.flatnonzero(rank==0)
    shift=np.empty_like(rank)
    shift[groups[start]]=np.floor(v[start]*n[start]).astype(int)
    return ((rank+shift[groups])%n+u)/n
def stratify(keys,u,v):
    _,g=np.unique(keys,return_inverse=True)
    return jitter(g.reshape(-1),u,v)
def randoms(batch,seed):
    # Per question and step arrays are independent. All policies use common random numbers.
    return np.stack([d.derive_item_rng(x['id']+'/S-grid',seed).random((32,2,K)) for x in batch])
def nextdraw(law,idx,u):
    # Query the same CDF several times without replicating the vocabulary by slot.
    rows=gpu(idx);ranks,width=index_inside(idx)
    cols=gpu(ranks)
    mat=torch.zeros((len(law),int(width.max())),dtype=torch.float64,device=law.device)
    mat[rows,cols]=u
    cdf=torch.cumsum(law,dim=1,dtype=torch.float64)
    mat*=cdf[:,-1:]
    selected=torch.searchsorted(cdf,mat.contiguous(),right=True)[rows,cols].clamp_max_(law.shape[1]-1)
    lo=torch.where(selected>0,cdf[rows,selected-1],0.)
    hi=cdf[rows,selected]
    residual=(mat[rows,cols]-lo)/(hi-lo)
    return selected,residual.clamp(0.,1.-2.**-53)
def root_laws(a,k,high):
    j=np.where(high,10,4)
    fixed=np.select([a==num('G4'),a==num('G10'),a==num('G6')],[4,10,6],default=j)
    quota=np.isin(a,[num(t) for t in ('IID','Root','Tail','G4','G10','G6','ArQuota','LatQuota','StrQuota','Sorted')])
    return np.select([quota&(k>=K-fixed),(a==num('GMix'))|(a==num('ArMix')),a==num('GShape')],[1,2,3],default=0)
def codes(step,arm,slot,own,history,source,rv):
    u=rv[own,step,0,slot].copy();v=rv[own,step,1,slot]
    grid=(arm>=num('G4'))&(arm<=num('GShape'))
    grid|=(arm==num('Tail' if step else 'Root'))|(arm==num('Sorted'))
    keys=(history[grid]*A+arm[grid])*4+source[grid]
    u[grid]=stratify(keys,u[grid],v[grid])
    ar=(arm>=num('ArChat'))&(arm<=num('ArQuota'))
    if not step:
        # Vilnis et al. 2023, definition 3, i=1,...,n, with a separate shift per source in ArQuota.
        group=(history[ar]*A+arm[ar])*4+source[ar]
        rank,n=index_inside(group)
        u[ar]=(rv[own[ar],0,0,slot[ar]-rank]+(rank+1)/(n+1))%1.
    lat=(arm==num('LatChat'))|(arm==num('LatQuota'))
    strat=(arm==num('StrChat'))|(arm==num('StrQuota'))
    if not step:
        for sel in (lat,strat):
            group=(history[sel]*A+arm[sel])*4+source[sel]
            rank,n=index_inside(group)
            if sel is lat:
                u[sel]=(rv[own[sel],0,0,slot[sel]-rank]+rank/n)%1.
            else:
                # Uniform permutation of strata in each source group via independent continuous keys.
                perm=np.lexsort((v[sel],group))
                rr=np.empty_like(rank);rr[perm]=rank
                u[sel]=(rr+u[sel])/n
    return u,ar|lat|strat
def children(state,h,t):
    z=h*(1<<24)+t
    _,ix,inv=np.unique(z,return_index=True,return_inverse=True)
    assert t.min()>=0 and t.max()<1<<24 and np.array_equal(z[ix][inv],z)
    return state.advance(gpu(t[ix]),gpu(h[ix])),inv.reshape(-1),ix
@torch.inference_mode()
def generate(e,batch,seed):
    native,plain=prompts(e,batch)
    b=prefill(e,e.base,e.rt,plain)
    if e.bad:b[:,e.bad]=-torch.inf
    state=State(e.tok,e.chat,native,1)
    z=state.initial[:,:e.v]
    ft=features(e,z.float(),b);ft=to_list(ft)
    _,pred=source_plan({a:[x[a] for x in ft] for a in ft[0]},e.alias)
    high=pred[:,1]>0
    q=filtered(dist(b));del b
    p=dist(z.float());mix=blend(p,q)
    order=torch.argsort(z,descending=True,stable=True)
    shape=torch.empty_like(mix).scatter_(1,order,mix.sort(descending=True).values)
    assert torch.equal(shape.gather(1,order),mix.sort(descending=True).values)
    n=len(batch);width=K*A
    active=np.arange(n*width);hist=active//width
    rv=randoms(batch,seed)
    paths=np.full((len(active),32),-1,np.int32)
    ncalls=0
    # Unshrunk expected initial token counts and distinctness under the IID 4/10 law.
    count=torch.where(torch.as_tensor(high,device=p.device),10,4)[:,None]
    occ=(1-(1-p.double())**(K-count)*(1-q.double())**count).sum(-1).cpu().numpy()
    for j in range(32):
        if j:
            z,hist,_=children(state,hist,prev)
            z=z[:,:e.v]
            p=dist(z.float())
        ncalls+=len(p)
        slot=active%K;arm=(active//K)%A;own=active//width
        src=root_laws(arm,slot,high[own]) if j==0 else np.zeros_like(arm)
        vals,ar=codes(j,arm,slot,own,hist,src,rv)
        uv=torch.as_tensor(vals,dtype=torch.float64,device='cuda')
        if j:
            uv[gpu(np.flatnonzero(ar))]=residual
        t=torch.empty(len(active),device='cuda',dtype=torch.long)
        res=torch.zeros_like(uv)
        branch=arm==num('Branch')
        for sid in range(4 if j==0 else 1):
            law=[p,q,mix,shape][sid] if not j else p
            ordered=arm>=num('LatChat')
            chosen=np.flatnonzero((src==sid)&~branch&~ordered)
            if len(chosen):
                ix=gpu(chosen)
                t[ix],res[ix]=nextdraw(law,hist[chosen],uv[ix])
            chosen=np.flatnonzero((src==sid)&ordered)
            if len(chosen):
                ix=gpu(chosen)
                which,inv=np.unique(hist[chosen],return_inverse=True)
                inv=inv.reshape(-1)
                vv,ii=torch.sort(law[gpu(which)],dim=1,descending=True,stable=True)
                pos,res[ix]=nextdraw(vv,inv,uv[ix])
                t[ix]=ii[gpu(inv),pos]
                del vv,ii
            del law
        take=np.flatnonzero(branch)
        if len(take):
            ii=gpu(hist[take])
            t[gpu(take)]=z.argmax(1)[ii] if j else order[ii,gpu(slot[take])]
        if not j:del mix,q,shape,order
        tok=t.cpu().numpy()
        paths[active,j]=tok
        live=~np.isin(tok,list(e.stops))
        residual=res[gpu(np.flatnonzero(live&ar))]
        del z,p,uv,res,t
        if j==31 or not live.any():break
        active=active[live];hist=hist[live];prev=tok[live]
    out=[]
    for i,x in enumerate(batch):
        block=paths[i*width:(i+1)*width].reshape(A,K,32)
        c='G10' if high[i] else 'G4'
        assert np.array_equal(block[num('IID'),:,0],block[num('Tail'),:,0])
        assert np.array_equal(block[num('Root'),:,0],block[num(c),:,0])
        assert len(set(block[num('Branch'),:,0]))==K
        converted={a:[s[s>=0].tolist() for s in block[l]] for l,a in enumerate(ARMS)}
        for a,sets in converted.items():
            for s in sets:
                assert 1<=len(s)<=32 and not e.stops.intersection(s[:-1]) and (s[-1] in e.stops or len(s)==32)
        out.append(dict(id=x['id'],msg=sha(request(x,'S')),paths=converted,features=ft[i],pred=pred[i].tolist(),expected=float(occ[i])))
    return out,ncalls
def bounded(e,batch,seed):
    try:return generate(e,batch,seed)
    except torch.cuda.OutOfMemoryError:
        if len(batch)==1:raise
    gc.collect();torch.cuda.empty_cache()
    print('split',len(batch),flush=True)
    k=len(batch)//2
    a,x=bounded(e,batch[:k],seed);b,y=bounded(e,batch[k:],seed)
    return a+b,x+y
def work(phase,models):
    test=phase=='test'
    plan=json.load(open(ROOT/'plan.json'))
    for f,h in plan['lock'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    add=json.load(open(ROOT/'addition.json'))
    assert hashlib.sha256((ROOT/'code/run.py').read_bytes()).hexdigest()==add['run_sha256']
    subset={r['id'] for r in read(ROOT/'data/manifest.jsonl') if r['cohort']=='A'}
    for m in models:
        e=None
        for task in ['pop','triv']:
            data=[{k:x[k] for k in ['id','variant','question']} for x in read(ROOT/'data'/f'{task}.jsonl') if not test or x['id'] in subset]
            data.sort(key=lambda x:len(x['question']))
            if test:data=data[:64]+data[-64:]
            dest=ROOT/('dev' if test else 'results')/task/m;dest.mkdir(exist_ok=True,parents=True)
            for j in range(0,len(data),64):
                target=dest/f'{j:05d}.json.gz'
                if target.exists():continue
                with open(dest/f'{j:05d}.lock','a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if target.exists():continue
                    if e is None:e=Engine(m)
                    torch.cuda.reset_peak_memory_stats()
                    st=time.monotonic();xs=data[j:j+64]
                    out,ops=bounded(e,xs,1771 if test else 96721)
                    assert [x['id'] for x in xs]==[x['id'] for x in out]
                    dur=time.monotonic()-st
                    tmp=target.with_suffix('.tmp')
                    with gzip.open(tmp,'wt',compresslevel=2) as f:
                        json.dump(dict(task=task,rows=out,ops=ops,info=e.info,sec=dur),f,separators=(',',':'),allow_nan=False)
                    tmp.replace(target)
                    print(time.strftime('%T'),m,task,j,len(xs),round(dur,2),ops,round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        del e
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':work(sys.argv[1],sys.argv[2:])
