"""Feature contract. All valid predictors come from the current and preceding fall only."""

from ipeds import *
from sklearn.model_selection import GroupKFold

SEED = 631213
FOLDS = 5
BASE_INPUTS = ["F", "S", "PT", "T", "K", "N", "tuition", "state", "instruction"]
ATTR = ["SECTOR", "MEDICAL", "FORM_F", "LOCALE", "HDEGOFR1", "OBEREG"]
EXTRA = {
    "none": [],
    "split": ["share_annual", "share_short"],
    "merged": ["share_year_or_less"],
    "annual": ["share_annual"],
    "short": ["share_short"],
}


def expansion(d, mode="split"):
    assert mode in EXTRA
    # Explicit projection, checks for unknown predictors in external audits.
    a = d[BASE_INPUTS + [k + "_lag" for k in BASE_INPUTS] + ATTR + EXTRA[mode]].astype("float64")
    assert np.isfinite(a.to_numpy()).all(), a.columns[~np.isfinite(a).all(axis=0)].tolist()
    x = pd.DataFrame(index=a.index)

    def sym(z, t):
        den = np.abs(z) + np.abs(t)
        return 2 * (z - t) / den.where(den.ne(0), 1)

    def money(z):
        return np.arcsinh(z / 1e3)

    for c in ["F", "S", "PT"]:
        x["log_" + c] = np.log1p(a[c])
        x["growth_" + c] = sym(a[c], a[c + "_lag"])
    for c in ["T", "K", "N"]:
        x["fraction_" + c] = a[c] / a.F
        x["change_" + c] = x["fraction_" + c] - a[c + "_lag"] / a.F_lag
    for c in ["tuition", "state", "instruction"]:
        x["amount_" + c] = money(a[c])
        x["growth_" + c] = sym(a[c], a[c + "_lag"])
    x["students_per_F"] = np.log1p(a.S / a.F)
    x["PT_fraction"] = a.PT / (a.PT + a.F)
    x["tuition_per_S"] = money(a.tuition / a.S)
    x["instruction_per_F"] = money(a.instruction / a.F)
    x["state_fraction"] = a.state / (a.tuition.abs() + a.state.abs()).replace(0, 1)
    x["public"] = (a.SECTOR == 1).astype(float)
    x["gasb"] = (a.FORM_F == 4).astype(float)
    x["medical"] = (a.MEDICAL == 1).astype(float)
    # NCES fixed category lists, not levels estimated on test institutions. Last category omitted.
    for i in [1, 2, 3]:
        x["locale_" + str(i)] = (a.LOCALE // 10 == i).astype(float)
    x["doctorate"] = a.HDEGOFR1.isin([11, 12, 13, 14]).astype(float)
    x["masters"] = (a.HDEGOFR1 == 20).astype(float)
    for i in range(1, 8):
        x["region_" + str(i)] = (a.OBEREG == i).astype(float)
    for c in EXTRA[mode]:
        x[c] = a[c]
    assert list(x) == list(dict.fromkeys(x))
    assert np.isfinite(x).all(axis=None)
    return x.reset_index(drop=True)


def normalize(train, pred):
    """Cap extreme quantitative changes from denominators near zero using training quantiles.
    No clipping of a contract proportion or an indicator, no leakage across folds.
    """
    cols = [c for c in train if c.startswith(("growth_", "change_", "log_", "amount_")) or "_per_" in c]
    assert list(train) == list(pred)
    lo, hi = train[cols].quantile([0.005, 0.995]).to_numpy()

    def trim(x):
        z = x.copy()
        z[cols] = np.clip(z[cols].to_numpy(), lo, hi)
        return z

    u, v = trim(train), trim(pred)
    mu, sd = u.mean(), u.std(ddof=0).replace(0, 1)
    return ((u - mu) / sd).reset_index(drop=True), ((v - mu) / sd).reset_index(drop=True)


def load_dev():
    d = pd.read_parquet(OUT / "development.parquet").sort_values(KEY).reset_index(drop=True)
    assert d.year.max() == 2015 and d.scorable.all() and not d.duplicated(KEY).any()
    return d


def splits(d):
    cv = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    rows = list(cv.split(d, groups=d.UNITID))
    for tr, te in rows:
        assert not set(d.UNITID.iloc[tr]) & set(d.UNITID.iloc[te])
    assert np.array_equal(np.sort(np.concatenate([te for tr, te in rows])), np.arange(len(d)))
    return rows


def dev_arrays(d, mode="split"):
    X = expansion(d, mode)
    return [(tr, te, *normalize(X.iloc[tr], X.iloc[te])) for tr, te in splits(d)]


def dev_keys(d):
    out = d[KEY + ["Y", "F_event", "S_event"]].copy()
    out["fold"] = -1
    for i, (tr, te) in enumerate(splits(d)):
        out.loc[te, "fold"] = i + 1
    return out


def loss(y, p):
    return float(np.mean((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2))


def cfg_hash(df):
    return hashlib.sha256(df[KEY].to_csv(index=False).encode()).hexdigest()
