"""Read original labeled URL files; never request the URLs listed in them."""
from pathlib import Path
import re, hashlib
import pandas as pd
from .features import parse_url

SOURCES={'URL-Phish':('65z9twcx3r','2','0e9c55e4-9adb-43f5-8403-1bbd143ebdb6','Dataset.csv','d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1'),
         'CompPhish':('fmbs4kp9wz','4','867c433a-8cf3-459e-bb07-54f0f83fea60','Mapping_File.xlsx','e6dda6a21d925f8aba36090f295b08e9808a5dfe8dd3276bf8cd82022855f14a')}

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read_source(path,source,url_col=None,label_col=None):
    path=Path(path)
    df=pd.read_csv(path,low_memory=False) if path.suffix.lower()=='.csv' else pd.read_excel(path)
    alias=lambda x: re.sub('[^a-z0-9]','',str(x).lower())
    def pick(names,override):
        if override:
            if override not in df: raise ValueError(f'Unknown column {override}')
            return override
        found=[c for c in df if alias(c) in names]
        if len(found)!=1: raise ValueError(f'{source}: expected one of {names}; found {found}; columns={list(df.columns)}. Specify column explicitly.')
        return found[0]
    uc=pick({'url','urls','websiteurl','rawurl','weburl','website','websitelink'},url_col)
    lc=pick({'label','labels','class','classlabel','target','status','result','category','type'},label_col)
    vals=pd.to_numeric(df[lc],errors='coerce')
    if (~vals.isin([0,1]) & df[lc].notna()).any(): raise ValueError(f'{source}: labels must be numeric 0=legitimate, 1=phishing; inspect original documentation.')
    out=[]; invalid=0
    for u,y in zip(df[uc],vals):
        if pd.isna(u) or pd.isna(y): invalid+=1; continue
        try: raw,_,_,g,key,_=parse_url(u)
        except (ValueError,UnicodeError): invalid+=1; continue
        out.append((raw,int(y),g,key,source))
    clean=pd.DataFrame(out,columns=['url','label','group','key','source'])
    if clean.empty: raise ValueError(f'No valid {source} rows')
    conflict=clean.groupby('key').label.nunique(); bad=set(conflict[conflict>1].index)
    clean=clean[~clean.key.isin(bad)]
    before=len(clean); clean=clean.drop_duplicates('key').reset_index(drop=True)
    audit=dict(source=source,raw_rows=len(df),invalid=invalid,conflicting_keys=len(bad),duplicates=before-len(clean),clean_rows=len(clean),phishing=int(clean.label.sum()),legitimate=int((clean.label==0).sum()),sha256=digest(path))
    return clean,audit

def combine(a,b):
    d=pd.concat([a,b],ignore_index=True)
    conflict=d.groupby('key').label.nunique(); bad=set(conflict[conflict>1].index)
    return d[~d.key.isin(bad)].drop_duplicates('key').reset_index(drop=True),len(bad)
