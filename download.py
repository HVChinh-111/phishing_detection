"""Download ONLY official dataset files (not URLs inside them); verify hashes."""
from pathlib import Path
from urllib.request import urlopen, Request
import shutil
from phishing_detector.data import SOURCES, digest

def main():
    root=Path('data'); root.mkdir(exist_ok=True)
    for name,(ident,version,fid,filename,sha) in SOURCES.items():
        path=root/filename
        if path.exists():
            if digest(path)!=sha: raise SystemExit(f'Checksum mismatch: {path}')
            print('Verified',path); continue
        url=f'https://data.mendeley.com/public-files/datasets/{ident}/files/{fid}/file_downloaded'
        temp=path.with_suffix(path.suffix+'.part')
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=60) as r, temp.open('wb') as f: shutil.copyfileobj(r,f)
            if digest(temp)!=sha: raise ValueError('SHA256 mismatch')
            temp.replace(path); print('Downloaded and verified',path)
        except Exception as e:
            temp.unlink(missing_ok=True)
            print(f'{name}: {e}. Download {filename} manually at https://data.mendeley.com/datasets/{ident}/{version} and place in data/.')
    if not all((root/v[3]).exists() for v in SOURCES.values()): raise SystemExit(1)
if __name__=='__main__': main()
