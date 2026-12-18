import unittest,tempfile
from pathlib import Path
import pandas as pd,numpy as np
from phishing_detector.features import parse_url, feature_frame
from phishing_detector.data import read_source
from phishing_detector.training import split, threshold, evaluate, models
class PipelineTests(unittest.TestCase):
    def test_feature_schema(self):
        f=feature_frame(['https://example.org','http://a.example.org/path?x=1']);self.assertEqual(f.shape,(2,27));self.assertTrue(np.isfinite(f).all().all()); self.assertEqual(f.loc[1,'query_params'],1)
    def test_group(self): self.assertEqual(parse_url('https://a.b.example.co.uk/path')[3], 'example.co.uk')
    def test_invalid(self):
        for u in ['file:///etc/passwd','https://','https://bad domain.org','https://example.org:99999']:
            with self.assertRaises(ValueError): parse_url(u)
    def test_canonical(self): self.assertEqual(parse_url('HTTPS://EXAMPLE.org:443')[4],parse_url('https://example.org/#foo')[4])
    def test_dedup(self):
        with tempfile.TemporaryDirectory() as f:
            p=Path(f)/'a.csv';pd.DataFrame({'url':['https://example.org','https://EXAMPLE.org/','https://bad.example.net','https://bad.example.net'],'label':[0,0,0,1]}).to_csv(p,index=False)
            d,a=read_source(p,'test');self.assertEqual(len(d),1);self.assertEqual(a['duplicates'],1);self.assertEqual(a['conflicting_keys'],1)
    def test_group_split(self):
        d=pd.DataFrame({'label':[i%2 for i in range(100)],'group':[f'd{i//2}.org' for i in range(100)]});tr,va,te=split(d,42);self.assertEqual(len(tr)+len(va)+len(te),100);self.assertFalse(set(d.group.iloc[tr])&set(d.group.iloc[te]))
    def test_threshold(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.3,.6,.9]);t=threshold(y,p);r=evaluate(y,p,t);self.assertEqual(r['fn'],0);self.assertEqual(r['fp'],0)
    def test_model_fit(self):
        X=feature_frame([f'https://domain{i}.example.org/abc' if i%2==0 else f'http://domain{i}.example.org/12345?q=123' for i in range(80)]);y=np.arange(80)%2
        for name,m in models(42).items():
            with self.subTest(model=name): m.fit(X,y);self.assertEqual(m.predict_proba(X).shape,(80,2))
if __name__=='__main__':unittest.main()
