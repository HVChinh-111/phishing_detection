"""Offline ablation on provided feature tables, using same canonical rows and split.
These source-provided features are NOT used in live URL inference.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from phishing_detector.data import read_source
from phishing_detector.features import parse_url, feature_frame
from phishing_detector.training import split, proba, threshold, evaluate

def align(d, raw, cols):
    rows=[]
    for v in raw.url:
        try: rows.append(parse_url(v)[4])
        except (ValueError,UnicodeError): rows.append(None)
    raw=raw.assign(key=rows).dropna(subset=['key']).drop_duplicates('key')
    mapped=d[['key','label']].merge(raw[['key','label',*cols]],on='key',how='left',validate='one_to_one',suffixes=('','_original'))
    if mapped.label_original.isna().any() or not (mapped.label==mapped.label_original).all(): raise ValueError('Source feature table does not match URL rows and labels')
    X=mapped[cols].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(X.to_numpy()).all(): raise ValueError('Non-finite published features')
    return X

def main():
    p=argparse.ArgumentParser();p.add_argument('--url-phish',default='data/Dataset.csv');p.add_argument('--comp-phish',default='data/Mapping_File.xlsx');p.add_argument('--comp-features',default='data/All_Features_threshold90.xlsx');p.add_argument('--out',default='artifacts');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True); metrics=[]; distributions=[]
    for name,source,path,fp in [('url_phish','URL-Phish',a.url_phish,a.url_phish),('comp_phish','CompPhish',a.comp_phish,a.comp_features)]:
        d,_=read_source(path,source); raw=pd.read_csv(fp) if fp.endswith('.csv') else pd.read_excel(fp)
        if name=='comp_phish':
            mapping=pd.read_excel(path); check=mapping.merge(raw[['serial_number','url','label']],on='serial_number',validate='one_to_one',suffixes=('_mapping','_table'))
            if len(check)!=len(mapping) or not check.url_mapping.eq(check.url_table).all() or not check.label_mapping.eq(check.label_table).all(): raise ValueError('CompPhish serial mismatch')
        cols=[c for c in raw.columns if c not in {'url','dom','tld','label','serial_number'}]
        X=align(d,raw,cols); y=d.label.to_numpy(); tr,va,te=split(d,a.seed)
        for variant,features in [('shared_url',feature_frame(d.url)),('published_'+str(len(cols)),X)]:
            m=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=31,l2_regularization=1,class_weight='balanced',random_state=a.seed)
            m.fit(features.iloc[tr],y[tr]);t=threshold(y[va],proba(m,features.iloc[va]));metrics.append(evaluate(y[te],proba(m,features.iloc[te]),t,experiment=name,model='HistGradientBoosting',split='test',feature_set=variant,feature_count=features.shape[1]))
            print(name,variant,'done',flush=True)
            for c in features.columns:
                for label in (0,1):
                    z=features.loc[y==label,c]; distributions.append(dict(source=name,feature_set=variant,label=label,feature=c,mean=z.mean(),median=z.median(),std=z.std(),missing=z.isna().sum()))
    pd.DataFrame(metrics).to_csv(out/'feature_ablation.csv',index=False);pd.DataFrame(distributions).to_csv(out/'feature_distributions.csv',index=False)
if __name__=='__main__': main()
