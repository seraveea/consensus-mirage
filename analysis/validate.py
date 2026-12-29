"""Check family sizes, all displayed totals, paired target definitions and archived anchors."""
from pathlib import Path
import numpy as np,csv
d=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader((d/f).open()))
def check(a,b):np.testing.assert_allclose(a,b,atol=2.e-9,rtol=0)
T={}
sizes=dict(bridge=325,shares=117,relative=91,pool_size=117,systems=44,matched=12,targets=24,rules=30,omit=30,explain=54)
for name,n in sizes.items():
    rows=read('results/'+name+'.csv')
    assert len(rows)==n and len({r['critical'] for r in rows})==1
    for r in rows:
        assert int(r['B'])==50000 and int(r['family_n'])==n
        key=(name,r['panel'],r['target'],r['item']); assert key not in T
        v,se,c,lo,hi=[float(r[t]) for t in ['pp','se','critical','lo','hi']]
        assert all(np.isfinite([v,se,c,lo,hi])) and se>0
        check([v-c*se,v+c*se],[lo,hi])
        T[key]=v
print(len(T),'intervals verified over',len(sizes),'families')
for name in {k[1] for k in T if k[0]=='bridge'}:
    def at(metric,f='bridge'):return T[f,name,'bridge',metric]
    for k in ['all','leader','other_with_leader','no_leader','low','strict_low','tie_low','upper']:
        check(at(k+'_before')-at(k+'_after'),at(k+'_drop'))
        if k!='all':check(at(k,'shares'),100*at(k+'_drop')/at('all_drop'))
    for stage in ['before','after','drop']:
        def val(item):return at(item+'_'+stage)
        check(val('all'),val('leader')+val('other_with_leader')+val('no_leader'))
        check(val('leader'),val('low')+val('upper'));check(val('low'),val('strict_low')+val('tie_low'))
    check(at('two_balanced','pool_size')-at('four','pool_size'),at('balanced_minus_four','pool_size'))
    check(at('leader_removed','relative'),100*at('leader_drop')/at('leader_before'))
for a in ['qa','low','high']:
    for target in ['Half','Common','fixed45','fixed20']:
        if a=='high' and target=='fixed45':continue
        def val(item):return T['systems',a,target,item]
        check(val('All'),(val('Chat')+val('Mix'))/2)
        check(val('Chat-Mix'),val('Chat')-val('Mix'))
        if target in ['Half','Common']:
            for f in ['rules','omit']:check(val('All'),np.mean([v for k,v in T.items() if k[:3]==(f,a,target)]))
    if a!='qa':
        r=next(r for r in read('checks/fresh_switch.csv') if r['stream']==a and r['setting']=='mean')
        check(T['systems',a,'Common','All'],float(r['estimate']))
for r in read('checks/switch.csv'):
    if r['setting']=='mean' and float(r['frac']) in [.5,1.]:
        check(T['systems','qa','Half' if float(r['frac'])==.5 else 'Common','All'],float(r['pp']))
for item in ['Chat','Mix','Chat-Mix']:
    def v(t):return T['targets','qa',t,item]
    check(v('high'),T['matched','qa','shared_by_start',item])
    check(v('45_blind'),T['systems','qa','fixed45',item])
    check(v('high')-v('45_proportional'),v('rate_by_source'))
    check(v('high_blind')-v('45_blind'),v('rate_blind'))
    check(v('high')-v('high_blind'),v('threshold_high'))
    check(v('45_proportional')-v('45_blind'),v('threshold_45'))
for tag,t in [('Joint','high'),('45','45_proportional'),('Change','rate_by_source')]:
    check(T['targets','qa',t,'Chat-Mix'],T['explain','All',tag,'switch'])
    for m in ['q8','q14','l31','rl','ol','All']:
        def term(j):return T['explain',m,tag,j]
        check(term('switch'),term('dP')+term('C1'))
raw=read('results/bridge_raw.csv');assert len(raw)==60
for a,b in zip(raw,read('cross/per_rule.csv')):
    check([float(a['cross24']),float(a['cross24_adj'])],[float(b['observed_cross']),float(b['independent'])])
priority=read('results/fixed_priority.csv');assert len(priority)==60
check(np.mean([float(r['switch']) for r in priority if r['priority']=='original' and r['target']=='own']),T['systems','qa','Common','All'])
est=read('protocol/estimates.csv');p=[r for r in est if r['planned']=='True'];s=[r for r in p if r['comparison'].endswith('_minus_earlier')]
assert len(p)==100 and len(s)==40 and all(float(r['joint_lo'])<=0<=float(r['joint_hi']) for r in s)
assert {r['endpoint'] for r in s}=={'passk','vote','gap','lossw'}
print('Checked components, rates, system and group differences, earlier tables, priority sensitivity and 40 scale intervals.')
if (d/'reference').exists():
    for file in sorted((d/'results').glob('*.csv')):
        x=read(file);y=read('reference/'+file.name)
        assert len(x)==len(y)
        for a,b in zip(x,y):
            for k in a:
                if a[k]!=b[k]:check(float(a[k]),float(b[k]))
    assert (d/'app_k.tex').read_bytes()==(d/'reference/app_k.tex').read_bytes()
    print('All tables and generated LaTeX match the frozen reference.')
