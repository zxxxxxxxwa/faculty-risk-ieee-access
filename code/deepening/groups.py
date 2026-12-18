"""Designs for direct group contrasts and their corresponding within-group slopes."""

from models import *
from sklearn.linear_model import LogisticRegression

GROUPS = ["private", "phd", "public_law", "small_dep"]


def load():
    s = read("bargaining_map.csv")
    d = order(read("study.parquet"))
    a = d.merge(
        s[["STABBR", "class_read", "public4", "only_ban"]], on="STABBR", how="left", validate="m:1"
    )
    assert a[KEY].equals(d[KEY])
    a["public_law"] = a.public4.where(a.private == 0)
    a["law_ban"] = a.only_ban.where(a.private == 0)
    a["prob"] = 100 * a.Y
    return a


def prepare(d, group, y, spec):
    alt = dict(private="private", phd="phd_old", public_law="law_ban", small_dep="small_dep_alt")
    label = alt[group] if spec == "definition" else group
    b = sample(d, spec)
    if y == "E_N":
        b = b.loc[b.Y.eq(1)]
    elif y == "hr_N":
        b = b.loc[b.R & b.hire3]
    b = b.dropna(subset=[label, y, "Q10"]).copy()
    b["group"] = b[label].astype(float)
    cl = (
        "STABBR"
        if group == "public_law"
        or spec == "state_cluster"
        or (spec == "definition" and group == "private")
        else "UNITID"
    )
    plus = ["D_F"] if y == "E_N" else (["Y"] if y == "hr_N" else [])
    omit = ["private"] if group == "private" else []
    if spec == "no_appropriations":
        omit += ["stateS", "gState"]
    mat = controls(b, plus, simple=spec == "simple", omit=omit)
    return b, mat, cl


def stats_meta(b, cl):
    left = b.group.eq(0)
    right = ~left
    return dict(
        **nobs(b, cl),
        cluster=cl,
        n0=int(left.sum()),
        n1=int(right.sum()),
        ids0=b.loc[left, "UNITID"].nunique(),
        ids1=b.loc[right, "UNITID"].nunique(),
        clusters0=b.loc[left, cl].nunique(),
        clusters1=b.loc[right, cl].nunique(),
        events0=int(b.loc[left, "Y"].sum()),
        events1=int(b.loc[right, "Y"].sum()),
        sdQ0=b.loc[left, "Q10"].std(),
        sdQ1=b.loc[right, "Q10"].std(),
    )


def diff(b, y, Z, cl):
    a = b.group.to_numpy()[:, None]
    V = np.column_stack([np.ones(len(b)), b.Q10, Z])
    X = np.column_stack([V, a * V])
    fit, meta = fit_cr(b[y], X, b[cl])
    left = unit(X.shape[1], 1)
    di = unit(X.shape[1], V.shape[1] + 1)
    # Some controls are constant within a subgroup. Only estimable contrasts are returned.
    c = fit(di)
    A = fit(left)
    B = fit(left + di)
    assert np.isclose(B["estimate"] - A["estimate"], c["estimate"])
    return dict(
        **c,
        **addprefix(A, "g0_"),
        **addprefix(B, "g1_"),
        rank=meta["rank"],
        k=meta["k"],
        condition=meta["condition"],
        controls="|".join(Z.columns),
    )


def trimmed(b, mat):
    z = mat.astype(float)
    v = (z - z.mean()) / z.std().replace(0, 1)
    clf = LogisticRegression(C=0.2, max_iter=2000, tol=1e-10, solver="lbfgs")
    prob = clf.fit(v, b.group).predict_proba(v)[:, 1]
    assert clf.n_iter_[0] < 2000
    return pd.Series(prob, index=b.index)


def level(b, y, Z, cl, w=None):
    mat = np.column_stack([np.ones(len(b)), b.group, Z])
    fit, meta = fit_cr(b[y], mat, b[cl], w)
    left = np.average(mat, axis=0, weights=w)
    left[1] = 0
    di = unit(mat.shape[1], 1)
    a = fit(left)
    r = fit(left + di)
    c = fit(di)
    assert np.isclose(r["estimate"] - a["estimate"], c["estimate"])
    return dict(
        **c,
        **addprefix(a, "g0_"),
        **addprefix(r, "g1_"),
        rank=meta["rank"],
        k=meta["k"],
        condition=meta["condition"],
        controls="|".join(Z.columns),
    )


def one(d, fam, g, y, s):
    b, z, cl = prepare(d, g, y, s)
    start = len(b)
    role = (
        "main" if s == "main" else ("check" if s in ["large", "simple", "definition"] else "diagnostic")
    )
    if fam == "IVa":
        b["score"] = np.nan
        b["use"] = True
        fit = diff(b, y, z, cl)
    else:
        z = z.assign(Q10=b.Q10)
        b["score"] = trimmed(b, z)
        b["use"] = True if s == "untrimmed" else b.score.between(0.05, 0.95)
        fit = level(b[b.use], y, z[b.use], cl)
    t = b.loc[b.use]
    meta = stats_meta(t, cl)
    r = dict(
        family=fam,
        test=g + "_" + y,
        group_name=g,
        outcome=y,
        spec=s,
        role=role,
        before=start,
        after=len(t),
        **meta,
        **fit,
    )
    sel = b[KEY + ["group", "score", "use"]].assign(family=fam, group_name=g, outcome=y, spec=s)
    return r, sel
