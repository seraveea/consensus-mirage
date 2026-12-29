"""Integrate the distribution of the four vote counts at K=8."""
from options import *
from math import factorial,comb
import numpy as np
from itertools import product
from collections import defaultdict
K=8
RANK=np.argsort(np.argsort([digest('v9-vote:'+s) for s in 'abcd']))
COUNTS=np.asarray([c for c in product(range(K+1),repeat=4) if sum(c)==K])
COEF=np.array([factorial(K)//np.prod([factorial(x) for x in c]) for c in COUNTS])
POW=(K+1)**np.arange(4)
MAP=np.full((K+1)**4,-1)
MAP[COUNTS@POW]=np.arange(len(COUNTS))
PEAK=COUNTS==COUNTS.max(axis=1,keepdims=True)
WIN=np.where(PEAK,RANK,99).argmin(axis=1)
UNIFORM=PEAK/PEAK.sum(axis=1,keepdims=True)
HITS=np.eye(K+1)[COUNTS]
COND=np.array([[float(coef)/comb(K,int(h)) for h in c] for coef,c in zip(COEF,COUNTS)])
def rotation(p,offset):
    # Split shift space at every wrap and every crossing of a label boundary.
    cut=p.cumsum()[:-1]
    edges=np.unique(np.r_[0.,1.,((np.r_[0.,cut][:,None]-offset)%1).ravel()])
    v=((edges[1:]+edges[:-1])[:,None]/2+offset)%1
    labels=np.searchsorted(cut,v,side='right')
    keys=POW[labels].sum(1)
    return np.bincount(MAP[keys],weights=np.diff(edges),minlength=len(COUNTS))
def strata(p):
    # For each stratum, integrate against the overlap with each label interval.
    cut=np.r_[0.,p.cumsum()]*K
    cut[-1]=K
    rows=np.diff(np.clip(cut[None,:]-np.arange(K)[:,None],0,1),axis=1)
    poly={0:1.}
    for row in rows:
        nxt=defaultdict(float)
        for j in np.flatnonzero(row>0):
            term=POW[j]
            for key,mass in poly.items():nxt[key+term]+=mass*row[j]
        poly=nxt
    v=np.zeros(len(COUNTS))
    for key,mass in poly.items():v[MAP[key]]=mass
    return v
def laws(p):
    order=np.argsort(-p,kind='stable')
    inv=MAP[COUNTS[:,order]@POW]
    iid=COEF*np.prod(p**COUNTS,axis=1)
    ar=rotation(p,np.arange(1,9)/9.)
    lat=rotation(p[order],np.arange(8)/8.)[inv]
    s=strata(p[order])[inv]
    v=np.stack([iid,ar,lat,s,s,strata(p)])
    assert v.min()>=-1.e-13 and abs(v.sum(1)-1).max()<1.e-11
    assert abs(v@COUNTS/8.-p).max()<1.e-11
    return v
def after(p,gold):
    # i.i.d. invalid-free wrong labels, conditional on the number of hits.
    q=p.copy()
    q[gold]=0.
    if not q.sum():return np.eye(9)[-1]
    q/=q.sum()
    q[gold]=1.
    weights=np.prod(q**COUNTS,axis=1)*COND[:,gold]
    h=HITS[:,gold]
    assert abs(weights@h-1).max()<1.e-11
    return (weights*UNIFORM[:,gold])@h
def analytic(P,gold):
    p=P/P.sum()
    v=laws(p)
    h=COUNTS[:,gold]
    u=UNIFORM[:,gold]
    scored=v@np.column_stack([h>0,WIN==gold,h/K,u,after(p,gold)[h],np.zeros((len(h),2))])
    assert abs(scored[0,3]-scored[0,4])<1.e-10
    assert abs(scored[:,2]-p[gold]).max()<1.e-10
    return scored
