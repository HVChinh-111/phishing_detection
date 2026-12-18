"""Select correct held-out examples exclusively for demonstrations (not evaluation)."""
import argparse,joblib,pandas as pd
from pathlib import Path
from phishing_detector.calibration import calibrated_scores
from phishing_detector.data import read_source, combine
from phishing_detector.features import feature_frame
from phishing_detector.training import split, proba
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--url-phish',default='data/Dataset.csv');p.add_argument('--comp-phish',default='data/Mapping_File.xlsx');p.add_argument('--out',default='artifacts');a=p.parse_args();out=Path(a.out)
    b=joblib.load(out/'model_pooled.joblib');d=combine(read_source(a.url_phish,'URL-Phish')[0],read_source(a.comp_phish,'CompPhish')[0])[0];_,_,te=split(d,b['seed']);h=d.iloc[te].copy()
    scores=proba(b['model'],feature_frame(h.url)[b['features']])
    h['score']=calibrated_scores(b.get('calibrator'), scores)
    h['prediction']=(h.score>=b['threshold']).astype(int)
    correct=h[h.label==h.prediction].copy();selected=[]
    for label in (0,1):
        c=correct[correct.label==label].drop_duplicates('group').sample(3,random_state=b['seed']).copy();selected.append(c)
    s=pd.concat(selected);s['url']=s.url.str.replace('https://','hxxps://',regex=False).str.replace('http://','hxxp://',regex=False).str.replace('.','[.]',regex=False);s['threshold']=b['threshold'];s[['url','source','label','prediction','score','threshold']].to_csv(out/'demo_samples.csv',index=False)
