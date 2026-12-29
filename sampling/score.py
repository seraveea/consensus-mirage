"""Lossless correctness, format, truncation and answer-group records. No output strings."""
from protocol import *
from policy import source_plan
import numpy as np
import os,gzip,sys,string,time,functools
from transformers import AutoTokenizer
xs=['q8','rl','l31']
tasks=['pop','triv','gsm']
A=ROOT/'analysis'
R=ROOT/'results'
raw={'pop':('pop',205),'triv':('triv',156),'gsm':('math',21)}
table=str.maketrans({c:' ' for c in string.punctuation+'‘’´'})
@functools.lru_cache(20000)
def tv(x):return ' '.join(re.sub(r'\b(a|an|the)\b',' ',x.lower().translate(table)).split())
def f1(q,g):
    if not q or not g:return 0.
    a,b=q.split(),g.split()
    return 2*sum((Counter(a)&Counter(b)).values())/(len(a)+len(b))
def labels(x,decoded):
    task=x['task']; res=[]
    for label in x['rows']:
        gold=label['gold']
        if task=='triv':ref={tv(s) for s in label['aliases']}
        if task=='pop':sub={s.casefold() for s in gold if s.strip()}
        target=dict(gold_answer=gold[0],gold_answers=gold)
        v={}
        for key,(text,cap) in decoded.items():
            s=score(target,'G' if task=='gsm' else 'S',text,cap)
            alt=False;token_f1=0.
            if not cap:
                if task=='pop':
                    alt=any(s0 in text.casefold() for s0 in sub)
                elif task=='triv':
                    z=tv(text)
                    alt=z in ref
                    token_f1=1. if alt and z else max((f1(z,g) for g in ref),default=0.)
                else:
                    nums=re.findall(r'(?<![\d.])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\d)',text)
                    alt=bool(nums) and Decimal(nums[-1].replace(',',''))==Decimal(gold[0])
            v[key]=dict(**s,alt=alt,f1=token_f1,cap=cap)
        res.append(v)
    return res
def pack(z,rank,task):
    def mask(a):return sum(int(r[a])<<j for j,r in enumerate(z))
    a=[mask(k) for k in ('correct','format_ok','cap','empty','alt')]
    a.append([rank.get(r['answer'],-1) for r in z])
    if task=='triv':a.append([r['f1'] for r in z])
    return a
def convert(m,task,chunk,data,tok):
    z=json.load(gzip.open(chunk))
    assert z['info']['model']==m and z['task']==task
    assert z['info']['protocol']==sha((ROOT/'code/protocol.py').read_text())
    assert z['info']['engine']==sha((ROOT/'code/engine.py').read_text())
    if task=='gsm':assert 'backend' in z
    stops=set(z['info']['stops'])
    k,cap=(8,512) if task=='gsm' else (16,32)
    names=['STD','P1','Base1','Shape','Fixed','Greedy']+(['Tuned','Gate'] if k==16 else [])
    assert [x['id'] for x in z['rows']]==[x['id'] for x in data]
    seqs=list(dict.fromkeys(tuple(t) for r in z['rows'] for a,b in r['paths'].items() if a!='Probe' for t in b))
    assert all(0<len(t)<=cap and (len(t)==cap or t[-1] in stops) and not stops.intersection(t[:-1]) for t in seqs)
    texts=tok.batch_decode([list(t[:-1] if t[-1] in stops else t) for t in seqs],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    allpairs={t:(s,t[-1] not in stops) for t,s in zip(seqs,texts)}
    for x,r in zip(data,z['rows']):
        assert r['msg']==sha(request(x,'G' if task=='gsm' else 'S'))
        p=r['paths']
        passed=None
        if k==16:
            probe,=p.pop('Probe')
            passed=int(probe[-1] in stops)
            assert 1<=len(probe)<=17 and not stops.intersection(probe[:-1]) and (passed or len(probe)==17)
        assert set(names)==set(p)
        assert all(len(p[n])==(1 if n=='Greedy' else k) for n in names)
        assert all(a[0]==b[0] for a,b in zip(p['Fixed'],p['P1']))
        assert r['lam']>0 or k!=16 or p['Gate']==p['STD']
        _,pred=source_plan({a:[b] for a,b in r['features'].items()},m)
        assert np.allclose(pred[0],r['pred'],rtol=1e-10,atol=1e-12) and (pred[0,1]>0)==(r['pred'][1]>0)
        sub={tuple(t):allpairs[tuple(t)] for paths in p.values() for t in paths}
        records=[]
        for label,vs in zip(x['rows'],labels(x,sub)):
            rank={s:i for i,s in enumerate(sorted({v['answer'] for v in vs.values() if v['answer']},key=lambda s:sha('v9-vote:'+s)))}
            arms={a:pack([vs[tuple(t)] for t in p[a]],rank,task) for a in names}
            records.append([label['idx'],arms])
        yield dict(id=x['id'],features=r['features'],pred=r['pred'],lam=r['lam'],passed=passed,records=records)
@functools.lru_cache(None)
def load(t):return sorted(read(ROOT/'data'/f'{t}.jsonl'),key=lambda x:len(x['question']))
@functools.lru_cache(None)
def token(m):return AutoTokenizer.from_pretrained((ROOT/'models'/m).resolve(),local_files_only=True)
def build(m,task):
    folder,total=raw[task]
    origin=R/folder/m;draft=R/'scored'/task/m
    draft.mkdir(exist_ok=True,parents=True)
    final=A/f'{m}-{task}.jsonl.gz'
    if final.exists():return True
    chunks=sorted(origin.glob('*.json.gz'))
    n=0
    for p in chunks:
        q=draft/p.name
        if q.exists():continue
        j=int(p.name.split('.')[0])
        tmp=q.with_suffix('.tmp')
        with gzip.open(tmp,'wt',compresslevel=4) as f:
            for v in convert(m,task,p,load(task)[j:j+64],token(m)):
                f.write(json.dumps(v,allow_nan=False,separators=(',',':'))+'\n')
        tmp.replace(q);n+=1
    if n:print(time.strftime('%T'),m,task,len(chunks),'of',total,flush=True)
    if len(chunks)==total:
        assert [p.name for p in chunks]==[f'{j:05d}.json.gz' for j in range(0,len(load(task)),64)]
        temp=final.with_suffix('.tmp')
        with gzip.open(temp,'wb',compresslevel=6) as f:
            for p in chunks:f.write(gzip.open(draft/p.name).read())
        temp.replace(final)
        return True
    return False
if __name__=='__main__':
    while True:
        ok=[build(m,t) for t in tasks for m in xs]
        if all(ok) or '--follow' not in sys.argv:break
        time.sleep(12)
