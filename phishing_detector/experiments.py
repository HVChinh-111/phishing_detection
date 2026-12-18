"""Data and metadata shared by the two follow-up experiments."""
import hashlib
import json
import platform
from importlib.metadata import version
from time import perf_counter

from .data import combine, read_source
from .features import feature_frame, PSL_BACKEND
from .training import proba

SEED = 42
BASELINE = "HistGradientBoosting"


def datasets():
    url, url_audit = read_source("data/Dataset.csv", "URL-Phish")
    comp, comp_audit = read_source("data/Mapping_File.xlsx", "CompPhish")
    pooled, _ = combine(url, comp)
    experiments = {"url_phish": (url, comp), "comp_phish": (comp, url), "pooled": (pooled, None)}
    return experiments, [url_audit["sha256"], comp_audit["sha256"]]


def other_source(frame, external):
    return external[~external.group.isin(set(frame.group)) & ~external.key.isin(set(frame.key))]


def versions():
    libraries = ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "optuna")
    return {"python": platform.python_version(), "psl_backend": PSL_BACKEND,
            **{package: version(package) for package in libraries}}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def study_prefix(hashes, library_versions, threads, trials):
    metadata = json.dumps([hashes, library_versions, threads, trials, SEED], sort_keys=True)
    return hashlib.sha256(metadata.encode()).hexdigest()[:16]


def url_latency_ms(model, repeats):
    url = "https://example.org/"
    proba(model, feature_frame([url]))
    start = perf_counter()
    for _ in range(repeats):
        proba(model, feature_frame([url]))
    return (perf_counter() - start) * 1000 / repeats
