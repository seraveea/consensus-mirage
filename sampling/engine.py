"""One path for one or many prompts. Branches have invariant prompt geometry."""
from protocol import *
import time,os,platform
import torch,numpy as np,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
import decoders as d
class State:
    def __init__(self,tok,model,strings,k):
        self.model=model
        x=tok(strings,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        mask=x.attention_mask
        pos=(mask.cumsum(-1)-1).clamp_min(0)
        r=model(input_ids=x.input_ids,attention_mask=mask,position_ids=pos,use_cache=True,logits_to_keep=1)
        self.kv=d._expand_past_key_values(r.past_key_values,k)
        self.mask=mask.repeat_interleave(k,0)
        self.pos=self.mask.sum(-1,keepdim=True)
        self.initial=r.logits[:,-1,:].contiguous()
    def advance(self,tid,idx):
        if idx is not None:
            self.kv.batch_select_indices(idx)
            self.mask=self.mask.index_select(0,idx)
            self.pos=self.pos.index_select(0,idx)
        self.mask=torch.cat((self.mask,torch.ones_like(self.pos)),1)
        r=self.model(input_ids=tid[:,None],attention_mask=self.mask,position_ids=self.pos,past_key_values=self.kv,
                     use_cache=True,logits_to_keep=1)
        self.kv=r.past_key_values
        self.pos+=1
        return r.logits[:,-1,:]
class Engine:
    def __init__(self,alias,staged=False):
        t=time.perf_counter()
        self.alias=alias
        loc=Path(os.environ.get('MODELS',ROOT/'models'))
        dirs=[(loc/m).resolve() for m in [alias,{'q14':'q14base','q8':'q8base','ol':'olbase'}.get(alias,'base')]]
        self.tok,self.rt=[AutoTokenizer.from_pretrained(p,local_files_only=True,padding_side='left') for p in dirs]
        for tok in [self.tok,self.rt]:
            if tok.pad_token_id is None: tok.pad_token=tok.eos_token
        self.chat,self.base=[AutoModelForCausalLM.from_pretrained(p,local_files_only=True,device_map={'':'cpu' if staged and p==dirs[0] else 'cuda:0'},
                           dtype=torch.bfloat16,attn_implementation='sdpa').eval() for p in dirs]
        d.validate_pair_vocab(self.chat,self.base,self.tok,self.rt)
        self.bad=d.get_mismatched_special_ids(self.tok,self.rt)
        self.v=min(len(self.tok),len(self.rt))
        self.stops=d._collect_stop_token_ids(self.tok,self.chat)|d._collect_stop_token_ids(self.rt,self.base)
        self.map=d.get_bpe_space_maps(self.rt,self.v)[0].to('cuda')
        self.breaks={i for t,i in self.rt.get_vocab().items() if 'Ċ' in t or '\n' in t}
        assert self.breaks and self.rt.encode('\n',add_special_tokens=False)[-1] in self.breaks
        self.cfg=json.load(open(ROOT/'code/settings.json'))
        torch.cuda.synchronize()
        self.info=dict(model=alias,load=time.perf_counter()-t,host=platform.node(),job=os.getenv('SLURM_JOB_ID'),gpu=torch.cuda.get_device_name(),
            pytorch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,numpy=np.__version__,
            stops=sorted(self.stops),mask=self.bad,vocab=self.v,engine=sha(Path(__file__).read_text()),protocol=sha((ROOT/'code/protocol.py').read_text()))
        print(self.info)
    @torch.inference_mode()
    def run(self,items,style,arm,seeds,limit=128):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        k=len(seeds); n=len(items); dual=arm in WINDOWS
        begin,end=WINDOWS.get(arm,(0,0))
        temperature=TEMPS.get(arm,0.6)
        msg=[request(x,style) for x in items]
        if arm!='Base':
            ps=[self.tok.apply_chat_template([dict(role='user',content=m)],tokenize=False,add_generation_prompt=True,
                 **({'enable_thinking':False} if self.alias in ['q8','q14'] else {})) for m in msg]
        if arm=='Base' or dual: rp=[m+'\nAnswer:' for m in msg]
        aligned=dual and any(p.endswith('\n') and not r.endswith('\n') for p,r in zip(ps,rp))
        tok=self.rt if arm=='Base' else self.tok
        main=State(tok,self.base if arm=='Base' else self.chat,rp if arm=='Base' else ps,k)
        aux=State(self.rt,self.base,rp,k) if dual else None
        rngs=[d.derive_item_rng(x['id']+'/'+style,s) for x in items for s in seeds]
        seq=[[] for _ in rngs]; active=list(range(n*k)); stop=[None]*len(seq)
        bc=[None]*n; weights=[0.]*n; refsteps=[0]*len(seq)
        for j in range(limit):
            if j==end:aux=None
            pl=(main.initial if not j else main.advance(tid,idx))[:,:self.v]
            if aux is not None:
                bl=(aux.initial if not j else aux.advance(tid,idx))[:,:self.v]
                if self.bad: bl[:,self.bad]=-torch.inf
                for i in active:refsteps[i]+=1
                if j==0:
                    prob,lam,diag=d.compute_tr_prefix_sr_probs(pl,bl,.6,self.cfg['HP' if arm=='GateOnly' else 'NoGate'],
                                                space_to_bare=self.map if aligned else None)
                    bc=diag['bc'].tolist();weights=lam.tolist();lam=lam.repeat_interleave(k)
                    if max(weights)==0:aux=None
                    del diag
                else:
                    if idx is not None:lam=lam.index_select(0,idx)
                    p=(pl.float()/.6).softmax(-1);q=(bl.float()/.6).softmax(-1)
                    q.masked_fill_(q<.05*q.amax(-1,keepdim=True),0.)
                    q/=q.sum(-1,keepdim=True)
                    prob=(1-lam[:,None])*p+lam[:,None]*q
                    prob/=prob.sum(-1,keepdim=True)
                    del p,q
                if j<begin:prob=(pl.float()/temperature).softmax(-1)
            else:prob=(pl.float()/temperature).softmax(-1)
            if j==0:prob=prob.repeat_interleave(k,0)
            sampled=d._sample_batch_gpu_rng(prob,[rngs[i] for i in active]).tolist()
            del pl,prob
            keep=[];tokens=[]
            for pos,(i,tokid) in enumerate(zip(active,sampled)):
                if tokid in self.stops:stop[i]=tokid
                elif arm=='Base' and style=='S' and tokid in self.breaks:
                    seq[i].append(tokid);stop[i]='newline'
                else:seq[i].append(tokid);keep.append(pos);tokens.append(tokid)
            if not keep:break
            idx=None
            if len(keep)<len(active):
                active=[active[i] for i in keep]
                idx=torch.tensor(keep,device='cuda')
            tid=torch.tensor(tokens,device='cuda')
        texts=tok.batch_decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if arm=='Base' and style=='S':
            texts=[t.partition('\n')[0] for t in texts]
        out=[]
        for m,x in enumerate(items):
            w=weights[m]
            ss=[]
            for i in range(m*k,(m+1)*k):
                cap=stop[i] is None
                ss.append(dict(seed=seeds[i%k],prediction=texts[i],tokens=len(seq[i]),cap=cap,
                               stop_reason='cap' if cap else 'newline' if stop[i]=='newline' else 'eos:'+str(stop[i]),base_forward_steps=refsteps[i] if arm!='Base' else len(seq[i])+int(not cap and stop[i]!='newline'),
                               mixed_steps=max(0,refsteps[i]-begin) if w>0 else 0))
            out.append({'B':bc[m],'lambda':w,'map':aligned,'samples':ss})
        torch.cuda.synchronize()
        sec=time.perf_counter()-start
        return out,dict(arm=arm,k=k,sec=sec,peak_GiB=torch.cuda.max_memory_allocated()/2**30,n=n,
                        tokens=sum(map(len,seq)),map=aligned)
def scored(xs,items,style):
    for a,x in zip(xs,items):
        for s in a['samples']:s.update(score(x,style,s['prediction'],s['cap']))
    return xs
def passed(probe):return not probe['cap'] and probe['tokens']<=16
