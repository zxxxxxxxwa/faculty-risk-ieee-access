"""Design matrices for the process and subgroup analyses."""

from support import *

RICH = [
    "logF",
    "logS",
    "fracN",
    "fracK",
    "fracPT",
    "gF",
    "gS",
    "gN",
    "tuitionS",
    "costF",
    "stateS",
    "gTuition",
    "gCost",
    "gState",
    "medical",
    "private",
]
SMALL = ["logF", "logS", "fracN", "fracK", "fracPT", "private"]


def controls(d, plus=(), simple=False, omit=(), state=False):
    x = d[[k for k in (SMALL if simple else RICH) + list(plus) if k not in omit]].astype(float)
    f = ["year"] + ([] if simple else ["STABBR" if state else "OBEREG"])
    mat = pd.concat([x, dummies(d, f)], axis=1)
    assert np.isfinite(mat).all(axis=None)
    return mat.loc[:, mat.nunique().gt(1)]


def sample(d, check):
    if check == "strict":
        return d[d.strict]
    if check == "large":
        return d[d.F.ge(100) & d.N.ge(10) & d.J.ge(10)]
    if check == "large20":
        return d[d.F.ge(100) & d.N.ge(20) & d.J.ge(20)]
    if check == "first":
        return d.sort_values(KEY).drop_duplicates("UNITID", keep="first")
    if check == "nonmed":
        return d[d.medical == 0]
    if check == "same":
        return d[d.stable_tenure & d.stable_sector & d.stable_state & d.cross3]
    if check == "oc":
        return d[d.oc_all_23]
    if check == "observed_positives":
        return d[d.hire_all_positive]
    if check == "raw_coverage":
        return d[d.original_EAL & d.original_EN]
    if check == "state_cluster":
        return d
    if check == "state_fe":
        return d
    if check == "pre2022":
        return d[d.year <= 2018]
    if check == "post2022":
        return d[d.year >= 2021]
    return d


def mean(d, y, cluster="UNITID", weights=None):
    if isinstance(y, str):
        y = d[y]
    fit, meta = fit_cr(y, np.ones((len(d), 1)), d[cluster], weights)
    return fit([1.0])


def reg(d, y, x, covs, cluster="UNITID", report_means=False, weights=None):
    assert x not in covs
    X = np.column_stack((np.ones(len(d)), d[x], covs))
    f, meta = fit_cr(d[y], X, d[cluster], weights)
    v = unit(X.shape[1], 1)
    out = dict(**f(v), rank=meta["rank"], condition=meta["condition"], controls="|".join(covs))
    if report_means:
        c = np.average(X, axis=0, weights=weights)
        c[1] = 0
        out.update(addprefix(f(c), "ref_"))
        out.update(addprefix(f(c + v), "event_"))
        out["ref_n"] = int(d[x].eq(0).sum())
        out["event_n"] = int(d[x].eq(1).sum())
        assert np.isclose(out["estimate"], out["event_estimate"] - out["ref_estimate"])
    return out


def add_meta(d, test, spec, role, model, family, y, x, cluster="UNITID"):
    return dict(
        family=family,
        test=test,
        spec=spec,
        role=role,
        y=y,
        x=x,
        model=model,
        cluster=cluster,
        events=int(d.Y.sum()),
        event_schools=int(d.loc[d.Y == 1, "UNITID"].nunique()),
        **nobs(d, cluster),
    )


def adjust(frame, counts):
    df = frame.copy()
    df["holm"] = np.nan
    for label, n in counts.items():
        ix = df.family.eq(label) & df.role.eq("main")
        assert ix.sum() == n, (label, n, ix.sum())
        df.loc[ix, "holm"] = holm(df.loc[ix, "p"])
    return df
