"""Network-free deterministic URL features; shared by training and prediction."""
import ctypes, ctypes.util, ipaddress, math, re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit
import pandas as pd

# Use the same offline domain parser during training and prediction.
try:
    _psl = ctypes.CDLL(ctypes.util.find_library('psl') or 'libpsl.so.5')
    _psl.psl_builtin.restype = ctypes.c_void_p
    _psl.psl_registrable_domain.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _psl.psl_registrable_domain.restype = ctypes.c_char_p
    _extract = None
    try:
        _psl.psl_builtin_sha1sum.restype = ctypes.c_char_p
        PSL_BACKEND = 'libpsl:' + _psl.psl_builtin_sha1sum().decode()
    except (AttributeError, OSError, TypeError): PSL_BACKEND = 'libpsl:unknown'
except OSError:
    import tldextract
    _extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
    PSL_BACKEND = 'tldextract:' + tldextract.__version__

@lru_cache(maxsize=65536)
def domain_group(host):
    if _extract:
        p = _extract(host)
        return '.'.join(filter(None,(p.domain,p.suffix))) or host
    result = _psl.psl_registrable_domain(_psl.psl_builtin(), host.encode('ascii'))
    return result.decode() if result else host

def parse_url(value):
    raw = str(value).strip()
    if not raw or len(raw)>8192 or any(ord(c)<32 or ord(c)==127 for c in raw):
        raise ValueError('Invalid URL length/control characters')
    if not re.match(r'^[a-z][a-z0-9+.-]*://',raw,re.I): raw='http://'+raw
    p=urlsplit(raw)
    if p.scheme.lower() not in ('http','https') or not p.hostname:
        raise ValueError('Only valid HTTP(S) URLs are supported')
    host=p.hostname.rstrip('.').encode('idna').decode('ascii').lower()
    if not host or any(c.isspace() for c in host): raise ValueError('Invalid host')
    port=p.port  # validate
    try: ipaddress.ip_address(host); ip=1
    except ValueError:
        ip=0
        if not re.fullmatch(r'[a-z0-9._-]+',host): raise ValueError('Invalid domain')
    group=host if ip else domain_group(host)
    # Canonical identity preserves path and query (including case), removes fragment.
    h=f'[{host}]' if ':' in host else host
    userinfo=p.netloc.rsplit('@',1)[0]+'@' if '@' in p.netloc else ''
    authority=userinfo+h+(f':{port}' if port and (p.scheme,port) not in [('http',80),('https',443)] else '')
    key=f'{p.scheme.lower()}://{authority}{p.path or "/"}'+('?' + p.query if p.query else '')
    return raw,p,host,group,key,ip

def entropy(s):
    return -sum((n/len(s))*math.log2(n/len(s)) for n in Counter(s).values()) if s else 0.

def extract_features(url):
    s,p,h,g,_,ip=parse_url(url); path=p.path; q=p.query; n=len(s)
    sub=h[:-len(g)].strip('.') if h!=g and h.endswith('.'+g) else ''
    return dict(url_length=n,host_length=len(h),path_length=len(path),query_length=len(q),
        host_dots=h.count('.'),subdomains=len(sub.split('.')) if sub else 0,
        path_depth=len([x for x in path.split('/') if x]),query_params=len(q.split('&')) if q else 0,
        digits=sum(c.isdigit() for c in s),digit_ratio=sum(c.isdigit() for c in s)/n,
        host_digit_ratio=sum(c.isdigit() for c in h)/len(h),url_entropy=entropy(s),host_entropy=entropy(h),
        hyphens=s.count('-'),host_hyphens=h.count('-'),dots=s.count('.'),underscores=s.count('_'),
        percent=s.count('%'),at_symbol=int('@' in p.netloc),has_ip=ip,https=int(p.scheme=='https'),
        punycode=int('xn--' in h),explicit_port=int(p.port is not None),
        tld_length=len(h.rsplit('.',1)[-1]) if not ip and '.' in h else 0,
        token_count=len(re.findall(r'[a-zA-Z0-9]+',s)),fragment_length=len(p.fragment),
        special_ratio=sum(not c.isalnum() for c in s)/n)

def feature_frame(urls):
    return pd.DataFrame([extract_features(u) for u in urls])
