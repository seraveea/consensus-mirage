import json,hashlib,re
from decimal import Decimal
from collections import Counter
from pathlib import Path
from evaluate import normalize_fact
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[17,29,41,53,67,79,97,109,127,139,151,167,179,191,211,227,239,251,263,277,293,307,317,331,347,359,373,389,401,419,431,443]+list(range(503,567,2))
PROBE=10007
TEMPS={'STD':0.60,'T85':0.85,'T105':1.05,'T125':1.25}
WINDOWS={'P1':(0,1),'P4':(0,4),'Fixed':(0,8),'P16':(0,16),'Full':(0,128),'Late':(8,16),'GateOnly':(0,8)}
TEMPLATES={
    'S':['Reply with just the answer, all on one line. ', 'Write the exact answer alone on a single line. '],
    'L':['Explain your choice in one sentence on line one. Put only the answer on line two. ',
         'Use two lines. Start with one sentence explaining your answer, then give the answer alone on the next line. '],
    'U':['Explain briefly and finish with the words "Final answer:" followed by the answer alone. '],
    'G':['Solve this problem. Give your reasoning, then write only the final number on the last line. ']}
def request(x,style):
    choice=TEMPLATES[style]
    return choice[x.get('variant',0)%len(choice)]+'Question: '+x['question'].strip()
def read(p):return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def dataset(split,task):
    items=read(ROOT/'data'/f'{split}-{task}.jsonl')
    for i,x in enumerate(items):x['variant']=i%2
    return items
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def score(x,style,t,cap):
    raw=t.strip()
    lines=raw.splitlines()
    last=lines[-1].strip() if lines else ''
    if style=='I':
        goal=x['gold']
        ok=raw==goal
        if isinstance(goal,dict):
            try: ok=json.loads(raw,object_pairs_hook=lambda z:z)==list(goal.items())
            except (ValueError,RecursionError):ok=False
        ans=raw;fmt=ok
    elif style=='G':
        ans=last.replace(',','')
        fmt=bool(re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?',last))
        ok=fmt and Decimal(ans)==Decimal(x['gold_answer'].replace(',',''))
    else:
        if style=='U':
            fragments=re.split('final answer:',raw,flags=re.I)
            last=fragments[-1].strip() if len(fragments)==2 else ''
        ans=normalize_fact(last)
        fmt=(len(lines)==(2 if style=='L' else 1) and bool(lines[0].strip())) if style!='U' else bool(last and fragments[0].strip())
        ok=bool(ans) and ans in {normalize_fact(a) for a in x['gold_answers']}
    return dict(answer=ans if not cap else '',empty=not raw,format_ok=fmt,correct=bool(not cap and ok))
def metrics(samples,x=None):
    import numpy as np
    hits=[int(s['correct']) for s in samples]
    votes=Counter(s['answer'] for s in samples if s['answer'])
    win=min(votes,key=lambda a:(-votes[a],sha('v9-vote:'+a))) if votes else ''
    return dict(passk=int(any(hits)),strict=int(any(s['correct'] and s['format_ok'] for s in samples)),
                one=sum(hits)/len(hits),first=hits[0],vote=int(any(s['answer']==win and s['correct'] for s in samples)) if win else 0,
                format_err=sum(not s['format_ok'] for s in samples)/len(hits),trunc=sum(s['cap'] for s in samples)/len(hits),
                empty=sum(s['empty'] for s in samples)/len(hits))
