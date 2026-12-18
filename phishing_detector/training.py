"""Reproducible within-source, cross-source and pooled group-held-out evaluation."""
import argparse, json, time, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,fbeta_score,
    roc_auc_score,average_precision_score,confusion_matrix,precision_recall_curve,brier_score_loss)
from sklearn.inspection import permutation_importance
from .data import read_source, combine
from .features import feature_frame, PSL_BACKEND

SEED=42

def models(seed):
    return {'LR_L2':make_pipeline(StandardScaler(),LogisticRegression(C=1,penalty='l2',class_weight='balanced',max_iter=2000,random_state=seed)),
            'LR_L1':make_pipeline(StandardScaler(),LogisticRegression(C=1,penalty='l1',solver='liblinear',class_weight='balanced',max_iter=2000,random_state=seed)),
            'DecisionTree':DecisionTreeClassifier(max_depth=14,min_samples_leaf=5,class_weight='balanced',random_state=seed),
            'RandomForest':RandomForestClassifier(n_estimators=150,max_depth=22,min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=2,random_state=seed),
            'HistGradientBoosting':HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=31,l2_regularization=1,class_weight='balanced',random_state=seed)}

def split(d,seed):
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    folds=[idx for _,idx in splitter.split(d,d.label,d.group)]
    # Group-disjoint folds: approximately 60/20/20; size can vary by domain.
    tr=np.concatenate(folds[:3]); va=folds[3]; te=folds[4]
    for i in [tr,va,te]:
        if d.iloc[i].label.nunique()!=2: raise ValueError('Split lacks a class; inspect domain concentration/group counts.')
    assert not set(d.group.iloc[tr]) & set(d.group.iloc[va])
    assert not set(d.group.iloc[tr]) & set(d.group.iloc[te])
    assert not set(d.group.iloc[va]) & set(d.group.iloc[te])
    return tr,va,te

def proba(m,X):
    return m.predict_proba(X)[:,list(m.classes_).index(1)]

def threshold(y,p):
    pr,rc,t=precision_recall_curve(y,p)
    score=5*pr[:-1]*rc[:-1]/np.maximum(4*pr[:-1]+rc[:-1],1e-12)
    # Select F2 only on validation, never test; prefer higher threshold on ties.
    return float(t[np.flatnonzero(score==score.max())[-1]]) if len(t) else .5

def evaluate(y,p,t,**meta):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(**meta,n=len(y),phishing=int(np.sum(y)),threshold=t,accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),f2=fbeta_score(y,pred,beta=2,zero_division=0),roc_auc=roc_auc_score(y,p) if len(set(y))==2 else np.nan,pr_auc_ap=average_precision_score(y,p) if len(set(y))==2 else np.nan,brier=brier_score_loss(y,p),tn=tn,fp=fp,fn=fn,tp=tp,fnr=fn/max(1,fn+tp),fpr=fp/max(1,fp+tn))

def experiment(d,name,external,out,seed,metrics,splits,errors):
    d=d.reset_index(drop=True); X=feature_frame(d.url); y=d.label.to_numpy(); tr,va,te=split(d,seed)
    for stage,idx in [('train',tr),('validation',va),('test',te)]:
        splits.append(dict(experiment=name,stage=stage,rows=len(idx),phishing=int(y[idx].sum()),domains=d.group.iloc[idx].nunique()))
    ext=None
    if external is not None:
        ext=external[~external.group.isin(set(d.group)) & ~external.key.isin(set(d.key))].reset_index(drop=True)
        splits.append(dict(experiment=name,stage='external',rows=len(ext),phishing=int(ext.label.sum()),domains=ext.group.nunique()))
        if ext.empty or ext.label.nunique()!=2:
            warnings.warn(f'{name}: external set empty or single-class after domain filtering; skipping external score'); ext=None
    Xe=feature_frame(ext.url) if ext is not None else None
    best=None
    for model_name,m in models(seed).items():
        t0=time.monotonic(); m.fit(X.iloc[tr],y[tr]); pv=proba(m,X.iloc[va]); t=threshold(y[va],pv)
        val=evaluate(y[va],pv,t,experiment=name,model=model_name,split='validation',seconds=time.monotonic()-t0)
        metrics.append(val)
        p=proba(m,X.iloc[te]); metrics.append(evaluate(y[te],p,t,experiment=name,model=model_name,split='test'))
        if ext is not None:
            metrics.append(evaluate(ext.label.to_numpy(),proba(m,Xe),t,experiment=name,model=model_name,split='external'))
        if name=='pooled':
            for source in d.source.unique():
                ix=te[d.source.iloc[te].to_numpy()==source]
                if len(ix) and len(set(y[ix]))==2:
                    metrics.append(evaluate(y[ix],proba(m,X.iloc[ix]),t,experiment=name,model=model_name,split='test:'+source))
        if best is None or val['pr_auc_ap']>best[0]: best=(val['pr_auc_ap'],model_name,m,t)
        print(name,model_name,'val AP',round(val['pr_auc_ap'],4),flush=True)
    _,mn,m,t=best
    joblib.dump(dict(model=m,threshold=t,features=list(X.columns),model_name=mn,source=name,sklearn_version=sklearn.__version__,psl_backend=PSL_BACKEND,seed=seed),out/('model_'+name+'.joblib'),compress=3)
    p=proba(m,X.iloc[te]); pred=(p>=t).astype(int)
    # Store errors as data (defanged URLs, never hyperlinks).
    for ix,pp,yy in zip(te,p,pred):
        if yy!=y[ix]: errors.append(dict(experiment=name,model=mn,source=d.source.iloc[ix],actual=int(y[ix]),predicted=int(yy),score=float(pp),url=d.url.iloc[ix].replace('https://','hxxps://').replace('http://','hxxp://').replace('.','[.]')))
    # Explain global feature influence using only a bounded validation sample.
    idx=pd.Series(va).sample(n=min(1500,len(va)),random_state=seed).to_numpy()
    imp=permutation_importance(m,X.iloc[idx],y[idx],scoring='average_precision',n_repeats=3,random_state=seed,n_jobs=1)
    pd.DataFrame({'feature':X.columns,'importance_mean':imp.importances_mean,'importance_std':imp.importances_std}).sort_values('importance_mean',ascending=False).to_csv(out/('importance_'+name+'.csv'),index=False)
    return dict(model=mn,threshold=t,validation_ap=best[0])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--url-phish',default='data/Dataset.csv'); ap.add_argument('--comp-phish',default='data/Mapping_File.xlsx'); ap.add_argument('--out',default='artifacts'); ap.add_argument('--seed',type=int,default=SEED)
    for s in ['a','b']:
        ap.add_argument('--'+s+'-url-col'); ap.add_argument('--'+s+'-label-col')
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    a,aa=read_source(args.url_phish,'URL-Phish',args.a_url_col,args.a_label_col); b,bb=read_source(args.comp_phish,'CompPhish',args.b_url_col,args.b_label_col)
    pooled,conflicts=combine(a,b)
    audit=dict(sources=[aa,bb],cross_duplicate_urls=len(set(a.key)&set(b.key)),cross_shared_domains=len(set(a.group)&set(b.group)),cross_conflicting_urls=conflicts,pooled_rows=len(pooled),seed=args.seed,sklearn_version=sklearn.__version__,psl_backend=PSL_BACKEND)
    (out/'dataset_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    metrics=[]; splits=[]; errors=[]; selected={}
    for name,d,external in [('url_phish',a,b),('comp_phish',b,a),('pooled',pooled,None)]:
        selected[name]=experiment(d,name,external,out,args.seed,metrics,splits,errors)
        pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False); pd.DataFrame(splits).to_csv(out/'splits.csv',index=False)
    pd.DataFrame(errors,columns=['experiment','model','source','actual','predicted','score','url']).to_csv(out/'errors.csv',index=False)
    (out/'selected.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    print('Finished:',out.resolve())
if __name__=='__main__': main()
