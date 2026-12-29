"""Choose first-token sources for exactly 16 completions. No outcomes, questions or references needed."""
import numpy as np
from pathlib import Path
import json
_ridge_path = Path(__file__).resolve().parents[1] / 'analysis/ridge.json'
coefficients = json.load(open(_ridge_path)) if _ridge_path.exists() else {}
def source_plan(features,model):
    """Rows are requests. Columns of the Boolean matrix mark the draws whose first token uses filtered base."""
    fit=coefficients.get(model,coefficients['transfer'])
    x=np.column_stack([np.asarray(features[k],dtype=float) for k in fit['fields']])
    if not np.isfinite(x).all():raise ValueError('Nonfinite feature')
    pred=(x-fit['mean'])/fit['scale']@np.asarray(fit['weights'])+fit['bias']
    j=np.where(pred[:,1]>0,10,4)
    use_base=np.arange(16)[None,:]>=16-j[:,None]
    return use_base,pred
def first_tokens(chat,filtered_base,uniforms,use_base):
    """Inputs are normalized probabilities (n,v), uniforms and a source mask (n,16)."""
    assert chat.shape==filtered_base.shape
    assert uniforms.shape==use_base.shape==(len(chat),16)
    assert ((0<=uniforms)&(uniforms<1)).all()
    tokens=np.empty(use_base.shape,dtype=int)
    for i,take in enumerate(use_base):
        for mask,p in [(take,filtered_base[i]),(~take,chat[i])]:
            assert (p>=0).all() and abs(p.sum()-1)<2e-5
            cdf=np.cumsum(p,dtype=float)
            tokens[i,mask]=np.searchsorted(cdf/cdf[-1],uniforms[i,mask],side='right')
    return tokens
if __name__=='__main__':
    import pandas as pd
    rng=np.random.default_rng(17)
    for m in ['q8','rl','l31']:
        A=Path(__file__).resolve().parents[1]/'analysis'
        f=pd.read_csv(A/f'{m}-final-features.csv.gz')
        plan,pred=source_plan(f,m)
        assert np.allclose(pred,f[['pred_pass','pred_draw']].values)
        assert np.array_equal(plan.sum(1),np.where(f.pred_draw>0,10,4))
        fixed=np.tile(np.array([[1.,0.,0.]]),(len(f),1))
        assert np.array_equal(first_tokens(fixed,fixed[:,::-1],rng.random(plan.shape),plan),2*plan)
        d=pd.read_csv(A/f'{m}-final.csv.gz')
        masks=d.pivot(index='id',columns='arm',values='mask').loc[f.id]
        from_q=(plan.cumsum(1)-1).clip(0)
        hits=np.where(plan,(masks.Base1.values[:,None]>>from_q)&1,(masks.STD.values[:,None]>>np.arange(16))&1)
        assert np.array_equal(hits@(1<<np.arange(16)),np.where(plan.sum(1)==10,masks.Q10,masks.Q4))
        print(m,len(plan),'source plans and masks checked')
