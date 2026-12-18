"""Predict one URL locally without fetching or resolving it."""
import argparse,json
from pathlib import Path
import joblib
from phishing_detector.features import feature_frame, PSL_BACKEND
from phishing_detector.training import proba

def predict(url,model_path):
    bundle=joblib.load(model_path) # only trusted locally produced artifact
    if bundle.get('psl_backend') != PSL_BACKEND:
        raise RuntimeError('PSL backend differs from training. Run python train.py on this machine.')
    X=feature_frame([url])[bundle['features']]; p=float(proba(bundle['model'],X)[0]);t=bundle['threshold']
    return dict(label=int(p>=t),prediction='Phishing' if p>=t else 'Legitimate',phishing_score=p,threshold=t,model=bundle['model_name'],note='Model score, not proof of safety; no network request made.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('url');ap.add_argument('--model',default=str(Path(__file__).resolve().parent/'artifacts/model_pooled.joblib'));a=ap.parse_args(); print(json.dumps(predict(a.url,a.model),indent=2))
