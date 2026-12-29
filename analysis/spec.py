import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
PRE=(HERE/'prefix' if (HERE/'prefix').exists() else HERE.parent/'prefix').resolve()
sys.path.insert(1,str(PRE/'code'))
PLANS=[('b8',8,5),('c8',8,0),('c16',16,0)]
SEEDS=[316019,405731]
ARMS=['IID','ArQuota','LatQuota','StrQuota','Sorted','G10']
RAW=HERE/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def integrity():
    z=json.load(open(HERE/'plan.json'))
    assert z['seeds']==SEEDS and z['arms']==ARMS and z['panels']==[list(x) for x in PLANS]
    for k,v in z['locks'].items():
        p=(PRE/k[7:] if k.startswith('prefix/') else HERE/k)
        assert sha(p)==v,k
