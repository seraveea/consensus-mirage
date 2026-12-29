"""Post hoc complete-system contrasts. Paired across all panels, starts, policies and rules."""
from curves import np,table,setup,policies,B,HERE,write,MODELS
from pathlib import Path
import csv
DEST=HERE.parent/'results'
def report(name,labels,z):
    assert z.shape==(B+1,len(labels))
    p=z[0];se=z[1:].std(0,ddof=1);assert np.all(se>1e-13)
    crit=np.quantile(np.max(np.abs((z[1:]-p)/se),1),.95,method='higher')
    with open(DEST/(name+'.csv'),'w') as f:
        w=csv.writer(f);w.writerow(['panel','target','item','pp','lo','hi','se','critical','B','family_n'])
        for lab,a,s in zip(labels,p,se):w.writerow([*lab,a,a-crit*s,a+crit*s,s,crit,B,len(labels)])
def collect(arm):
    data=[(n,x,np.random.default_rng(713101+i),pairs) for i,(n,x,rng,pairs) in enumerate(setup(arm))]
    z=[]; feas=1
    targets=['Half','Common']+(['fixed45'] if arm!='high' else [])+['fixed20']
    for b in [0]+[min(B-i,256) for i in range(0,B,256)]:
        y=table(data,b);u=y.mean(0,keepdims=True)
        feas=min(feas,u[:,:,:,1,...,0].sum(-1).min())
        out=[]
        for t in targets:
            p,c=policies(u,fixed=int(t[5:])/100) if t.startswith('fixed') else policies(y,.5 if t=='Half' else 1)
            out.append(p[:,:,1,1:]-p[:,:,0,0,None])
        z.append(np.stack(out,axis=1))
    print(arm,feas,len(z),flush=True)
    return targets,np.concatenate(z)
def main():
    groups=[];rule=[];loo=[]; g=[];r=[];l=[]
    for arm in ['qa','low','high']:
        targets,z=collect(arm)
        for i,t in enumerate(targets):
            x=z[:,i]
            m=x[:,::2].mean((1,2));c=x[:,1::2].mean((1,2))
            for n,a in zip(['All','Chat','Mix','Chat-Mix'],[(m+c)/2,c,m,c-m]):
                g.append((arm,t,n));groups.append(a)
                print(g[-1],a[0],flush=True)
            if 'fixed' in t:continue
            for j,name in enumerate(['Arithmetic','Lattice','Stratified','PrefixSorted','PrefixID']):
                r.append((arm,t,name));rule.append(x[:,:,j].mean(1))
            for j,name in enumerate(MODELS):
                l.append((arm,t,name));loo.append(x[:,np.arange(10)//2!=j].mean((1,2)))
    for name,labels,cols in [('systems',g,groups),('rules',r,rule),('omit',l,loo)]:
        report(name,labels,np.array(cols).T)
if __name__=='__main__':main()
