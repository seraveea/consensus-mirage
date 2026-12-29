"""One-decision interventions, with no access to answer strings or labels."""
from engine import *
from common import *
import sys
@torch.inference_mode()
def prefill(e,model,tok,prompts):
    x=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
    pos=(x.attention_mask.cumsum(-1)-1).clamp_min(0)
    return model(**x,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1,:e.v].float()
@torch.inference_mode()
def stage(m,items):
    e=Engine(m,staged=True)
    raw=[]
    for j in range(0,len(items),40):
        native,plain=prompts(e,items[j:j+40])
        b=prefill(e,e.base,e.rt,plain)
        if e.bad:b[:,e.bad]=-torch.inf
        raw.append(b.cpu())
    del e.base
    torch.cuda.empty_cache()
    e.chat.to('cuda')
    return e,torch.cat(raw)
def entropy(p):return -torch.special.xlogy(p,p).sum(-1)
def dist(z):return (z/.6).softmax(-1)
def filtered(x):
    p=x.masked_fill(x<.05*x.amax(-1,keepdim=True),0.)
    return p/p.sum(-1,keepdim=True)
def blend(p,q,w=.35):
    v=(1-w)*p+w*q
    return v/v.sum(-1,keepdim=True)
def features(e,z,b):
    p=dist(z);r=dist(b);q=filtered(r);pi=blend(p,q)
    bare=torch.zeros_like(q).scatter_add_(1,e.map.expand(len(q),-1),q)
    top=p.argmax(-1,keepdim=True)
    return dict(chat_h=entropy(p),base_h=entropy(r),q_h=entropy(q),
                chat_peak=p.amax(-1),base_peak=r.amax(-1),h_gain=entropy(pi)-entropy(p),
                clash=(top[:,0]!=bare.argmax(-1)).float(),bc=(p*bare).sqrt().sum(-1),
                overlap=(p*q).sqrt().sum(-1),new_mass=(bare*(p<.01)).sum(-1),
                base_agree=bare.gather(1,top).squeeze(1),mass_ratio=(q*(p<.001)).sum(1))
def to_list(f):
    return [dict(zip(f.keys(),row)) for row in torch.stack(list(f.values()),1).cpu().tolist()]
@torch.inference_mode()
def develop(m):
    items=cohort(m,'seen')
    e,base=stage(m,items)
    out=[]
    for j in range(0,len(items),40):
        batch=items[j:j+40]
        native,plain=prompts(e,batch)
        z=prefill(e,e.chat,e.tok,native)
        feats=features(e,z,base[j:j+len(batch)].cuda())
        out.extend(dict(id=x['id'],msg=sha(request(x,'S')),**f) for x,f in zip(batch,to_list(feats)))
    completed(ROOT/'analysis'/f'{m}-features.json',out)
    print(time.strftime('%T'),m,len(out))
if __name__=='__main__':
    for m in sys.argv[1:]:
        develop(m)
        torch.cuda.empty_cache()
