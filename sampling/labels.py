"""All label extraction is reference independent. Invalid slots are wrong and cast no vote."""
import re,unicodedata
from fractions import Fraction
from layout import *
from evaluate import normalize_fact
from functools import lru_cache
def trim(q):
    return ' '.join(unicodedata.normalize('NFKC',q).strip().lower().replace('−','-').split())
def final(text):
    return trim(text.strip().splitlines()[-1]) if text.strip() else ''
number=r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:\s*/\s*[+-]?[0-9]+)?'
pat=re.compile(number)
@lru_cache(50000)
def numeric(s):
    if len(s)>128 or not pat.fullmatch(s):return ''
    parts=s.replace(',','').replace(' ','').split('/')
    try:
        num=Fraction(parts[0]);den=int(parts[1]) if len(parts)>1 else 1
        return str(num/den)
    except (ZeroDivisionError,ValueError):return ''
def unwrap(s):
    # Peel common presentation markers but never search the reasoning for an answer.
    s=re.sub(r'^(?:final answer\s*[:=]|answer\s*[:=]|####)\s*','',s).strip()
    for _ in range(4):
        for a,b in [(r'\boxed{','}'),('**','**'),('$','$'),(r'\(',r'\)'),(r'\[',r'\]'),('`','`')]:
            if s.startswith(a) and s.endswith(b) and len(s)>len(a)+len(b):
                s=s[len(a):-len(b)].strip();break
        else:break
    if s.startswith('$'):s=s[1:].strip()
    f=re.fullmatch(r'\\(?:d?frac)\{([+-]?[0-9]+)\}\{([+-]?[0-9]+)\}',s)
    if f:s=f.group(1)+'/'+f.group(2)
    return s
def parse(t,text,cap):
    if t in QA:
        ans=normalize_fact(text.strip().splitlines()[-1]) if not cap and text.strip() else ''
        return (ans,)
    s='' if cap else final(text)
    if t=='bool':
        v=s.strip('.*! \t"`')
        return (v if v in ('yes','no') else '',s)
    if t=='gsm':
        raw=unwrap(s)
        return (numeric(raw),s,raw if numeric(raw) else '')
    raise KeyError(t)
def judge(t,fields,label):
    if t in QA:
        aliases=set(map(normalize_fact,label['gold']))-{''}
        return [bool(fields[0]) and fields[0] in aliases]
    gold=trim(label['gold'][0])
    if t=='bool':return [v==gold for v in fields]
    ans=numeric(gold)
    assert ans!=''
    return [fields[0]==ans,fields[1]==gold,fields[0]==ans]
def variants(t):
    if t in QA:return ['exact']
    return ['binary','literal'] if t=='bool' else ['numeric','literal','lexical']
if __name__=='__main__':
    for a,b in [('1,500','1500'),('0.25','1/4'),('3 / 6','1/2'),('4/0',''),('-1,23',''),('12 kg',''),('2.00','2'),('-.50','-1/2'),('','')]:
        assert numeric(a)==b,(a,b,numeric(a))
    for s,y in [('5\\n12','12'),('guess 1 or 12',''),('Answer: $4.0','4'),(r'\boxed{\frac{1}{4}}','1/4')]:
        assert parse('gsm',s.replace('\\n','\n'),False)[0]==y
        assert parse('gsm',s,True)[0]==''
    for text in ['YeS.','**yes**',' no!','yes, because','yes or no','']:
        assert parse('bool',text,False)[0] in ['yes','no','']
    a=sorted_inputs('gsm')
    assert all(numeric(x['rows'][0]['gold'][0]) for x in a)
    print('All GSM gold values parse. Label fixtures passed.')
