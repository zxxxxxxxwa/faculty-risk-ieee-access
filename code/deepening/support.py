"""Common locations, exact keys and inference for the deepening study.
All paths relative to this study. Never alter frozen forecasts or base data.
"""

from pathlib import Path
import sys, json, hashlib, importlib, warnings

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
import ipeds as src
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT, RAW, PRE, OLD = src.ROOT, src.RAW, src.OUT, src.RES
F = RAW / "deepening"
DATA = PRE / "deepening"
OUT = src.RES.parent / "analysis"
KEY = ["UNITID", "year"]
SEED = 631213


def write(df, name, folder=OUT):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    if name.endswith(".parquet"):
        df.to_parquet(folder / name, index=False, compression="zstd")
    else:
        df.to_csv(
            folder / name, encoding="utf-8", lineterminator="\n", float_format="%.16g", index=False
        )
    return df


def savejson(item, name, folder=OUT):
    (folder / name).write_text(
        json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read(name, folder=DATA):
    fp = folder / name
    if name.endswith(".parquet"):
        return pd.read_parquet(fp)
    return pd.read_csv(
        fp, low_memory=False, float_precision="round_trip", keep_default_na=False, na_values=[""]
    )


def check_key(d, key=KEY):
    assert d[key].notna().all(axis=None) and not d.duplicated(key).any(), key
    return d


def order(d):
    return check_key(d).sort_values(KEY).reset_index(drop=True)


def holm(a):
    a = np.asarray(a, dtype=float)
    z = np.where(np.isnan(a), 1.0, a)
    assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1
    return multipletests(z, method="holm")[1]


def linear_stat(est, se, groups):
    assert np.isfinite(est) and np.isfinite(se) and se > 0 and groups > 1, (est, se, groups)
    half = stats.t.ppf(0.975, groups - 1) * se
    return dict(
        estimate=float(est),
        se=float(se),
        lo=float(est - half),
        hi=float(est + half),
        p=float(2 * stats.t.sf(abs(est / se), groups - 1)),
    )


def cluster_sums(a, ids):
    a = np.asarray(a, float)
    assert len(a) == len(ids) and np.isfinite(a).all() and pd.notna(ids).all()
    z, c = np.unique(ids, return_inverse=True)
    out = np.zeros((len(z),) + a.shape[1:], float)
    np.add.at(out, c, a)
    return out


def nobs(d, id="UNITID"):
    return dict(
        n=len(d),
        schools=d.UNITID.nunique(),
        clusters=d[id].nunique(),
        first=int(d.year.min()),
        last=int(d.year.max()),
    )


def addprefix(dic, pre):
    return {pre + k: v for k, v in dic.items()}


def fit_cr(y, X, ids, w=None):
    """Unpenalized weighted linear projection, CR1 covariance, t(G-1).
    Covariance clusters the weighted residual scores by original school.
    Scaling for numerical stability does not change fitted values.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    if w is None:
        w = np.ones(n)
    w = np.asarray(w, float)
    assert (
        y.shape == w.shape == (n,)
        and np.isfinite(X).all()
        and np.isfinite(y + w).all()
        and (w > 0).all()
    )
    scale = np.sqrt((X**2 * w[:, None]).mean(axis=0))
    scale[scale == 0] = 1
    root = np.sqrt(w)
    Z = X * root[:, None] / scale
    u, s, v = np.linalg.svd(Z, full_matrices=False)
    r = int((s > s[0] * 1e-10).sum())
    inv = v[:r].T / s[:r] @ u[:, :r].T
    b = (inv @ (root * y)) / scale
    resid = y - X @ b
    inf = cluster_sums(inv.T * ((root * resid)[:, None]) / scale, ids)
    G = len(inf)
    assert G > 1 and n > r
    V = inf.T @ inf * (G / (G - 1)) * ((n - 1) / (n - r))

    def contrast(l):
        l = np.asarray(l, float)
        if r < k:
            assert np.allclose(l / scale @ v[:r].T @ v[:r], l / scale, rtol=1e-7, atol=1e-9), (
                "Unestimable contrast"
            )
        return linear_stat(l @ b, np.sqrt(l @ V @ l), G)

    return contrast, dict(
        n=n, k=k, rank=r, G=G, coef=b, vcov=V, residual=resid, condition=s[0] / s[r - 1]
    )


def unit(k, j):
    vec = np.zeros(k)
    vec[j] = 1
    return vec


def dummies(d, fields):
    # Numeric or string categories, reference group removed.
    assert d[fields].notna().all(axis=None)
    return pd.get_dummies(d[fields].astype(str), drop_first=True, dtype=float)
