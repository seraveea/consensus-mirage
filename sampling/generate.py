"""Shared token histories within a prompt, with source and method specific randomization."""
from layout import *
import run as g
from run import torch,np,gc,time,fcntl,gzip
def randoms(batch,seed,t,cap):
    if t in QA:
        assert cap==32
        return g.randoms(batch,seed)
    return np.stack([g.d.derive_item_rng(x['id']+'/'+t+'-grid',seed).random((cap,2,16)) for x in batch])
def pattern(panels,seeds):
    return np.asarray([(c,s,g.num(a),k,int(k>=8-j)) for c,j in enumerate(panels.values())
         for s in range(len(seeds)) for a in POLICIES for k in range(8)],dtype=np.int64)
@torch.inference_mode()
def generate(e,batch,t,cap,panels,seeds):
    need=any(panels.values())
    msgs=[message(x,t) for x in batch]
    native=[e.tok.apply_chat_template([dict(role='user',content=m)],tokenize=False,add_generation_prompt=True,
              **({'enable_thinking':False} if e.alias in ['q8','q14'] else {})) for m in msgs]
    if need:
        b=g.prefill(e,e.base,e.rt,[m+'\nAnswer:' for m in msgs])
        if e.bad:b[:,e.bad]=-torch.inf
        q=g.filtered(g.dist(b));del b
    state=g.State(e.tok,e.chat,native,1)
    template=pattern(panels,seeds);n=len(batch);width=len(template)
    rv=np.concatenate([randoms(batch,seed,t,cap) for seed in seeds])
    active=np.arange(n*width);hist=active//width
    paths=np.full((n*width,cap),-1,np.int32)
    for j in range(cap):
        if j:z,hist,_=g.children(state,hist,prev)
        else:z=state.initial
        p=g.dist(z[:,:e.v].float());del z
        panel,s,arm,slot,source=template[active%width].T
        own=active//width
        src=source if not j else np.zeros_like(slot)
        groups=(hist*len(panels)+panel)*len(seeds)+s
        u,ar=g.codes(j,arm,slot,own+s*n,groups,src,rv)
        uv=torch.as_tensor(u,dtype=torch.float64,device=p.device)
        if j:uv[g.gpu(np.flatnonzero(ar))]=residual
        t=torch.empty(len(active),device=p.device,dtype=torch.long)
        res=torch.zeros_like(uv)
        ordered=arm>=g.num('LatChat')
        for sid in range(2 if need and not j else 1):
            law=p if not sid else q
            chosen=np.flatnonzero((src==sid)&~ordered)
            if len(chosen):
                idx=g.gpu(chosen)
                t[idx],res[idx]=g.nextdraw(law,hist[chosen],uv[idx])
            chosen=np.flatnonzero((src==sid)&ordered)
            if len(chosen):
                idx=g.gpu(chosen)
                which,inv=np.unique(hist[chosen],return_inverse=True)
                prob,order=torch.sort(law[g.gpu(which)],dim=1,descending=True,stable=True)
                pos,res[idx]=g.nextdraw(prob,inv.reshape(-1),uv[idx])
                t[idx]=order[g.gpu(inv.reshape(-1)),pos]
                del prob,order
            del law
        if not j and need:del q
        tok=t.cpu().numpy();paths[active,j]=tok
        live=~np.isin(tok,list(e.stops))
        residual=res[g.gpu(np.flatnonzero(live&ar))]
        del p,uv,res,t
        if j==cap-1 or not live.any():break
        active=active[live];hist=hist[live];prev=tok[live]
    out=[]
    for i,x in enumerate(batch):
        block=paths[i*width:(i+1)*width]
        record={}
        for c,key in enumerate(panels):
            v=block[template[:,0]==c].reshape(len(seeds),len(POLICIES),8,cap)
            record[key]=[[[slot[slot>=0].tolist() for slot in arm] for arm in run] for run in v]
        out.append(dict(id=x['id'],msg=digest(msgs[i]),panels=record))
    return out
def bounded(e,batch,t,cap,panels,seeds):
    try:return generate(e,batch,t,cap,panels,seeds)
    except torch.cuda.OutOfMemoryError:
        if len(batch)==1 and len(seeds)==1:raise
    gc.collect();torch.cuda.empty_cache()
    if len(batch)>1:
        n=len(batch)//2
        return bounded(e,batch[:n],t,cap,panels,seeds)+bounded(e,batch[n:],t,cap,panels,seeds)
    n=len(seeds)//2
    aa=bounded(e,batch,t,cap,panels,seeds[:n])
    bb=bounded(e,batch,t,cap,panels,seeds[n:])
    for key in panels:aa[0]['panels'][key].extend(bb[0]['panels'][key])
    return aa
def work(jobs,conf,root,checkpath):
    e=None
    for job in jobs:
        cfg=conf[job]
        m=cfg['model'];size=cfg['size']
        if e is not None and (e.alias!=m or (any(cfg['panels'].values()) and e.base is None)):
            del e
            gc.collect();torch.cuda.empty_cache();e=None
        for t in cfg['tasks']:
            data=[{k:v for k,v in x.items() if k!='rows'} for x in sorted_inputs(t)]
            dst=root/job/t;dst.mkdir(exist_ok=True,parents=True)
            for j in range(0,len(data),size):
                path=dst/f'{j:05d}.json.gz'
                if path.is_file():continue
                with open(dst/f'{j:05d}.lock','a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if path.exists():continue
                    if e is None:
                        e=g.Engine(m)
                        if not any(cfg['panels'].values()):
                            del e.base;e.base=None;gc.collect();torch.cuda.empty_cache()
                    start=time.monotonic()
                    batch=data[j:j+size]
                    torch.cuda.reset_peak_memory_stats()
                    x=bounded(e,batch,t,cfg['cap'],cfg['panels'],cfg['seeds'])
                    assert [z['id'] for z in x]==[z['id'] for z in batch]
                    total=sum(len(slot) for z in x for panel in z['panels'].values() for run in panel for arm in run for slot in arm)
                    tmp=path.with_suffix('.tmp')
                    with gzip.open(tmp,'wt',compresslevel=2) as f:
                        json.dump(dict(task=t,start=j,config=cfg,info=e.info,plan=hashfile(checkpath),rows=x),
                                  f,separators=(',',':'),allow_nan=False)
                    tmp.replace(path)
                    print(time.strftime('%T'),job,t,j,len(batch),total,round(time.monotonic()-start,2),
                          round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
if __name__=='__main__':
    ensure()
    work(sys.argv[1:] or list(CONFIG),CONFIG,R,HOME/'plan.json')
