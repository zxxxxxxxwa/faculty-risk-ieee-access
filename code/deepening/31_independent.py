"""Validate all published numerical estimates via statsmodels, without the production estimators.
Use the frozen risk predictions, raw-verified cohort, school-level survey tables and fixed design weights.
Re-derive changes, denominators, groups, conditioning variables, comparisons and CR1 inference.
"""

from support import *
import statsmodels.api as sm
from sklearn.metrics import average_precision_score
from pathlib import Path

annual = read("annual.parquet")
study = read("study.parquet")
weights = {a: read(a + "_weights.parquet", OUT) for a in ["III", "IIIc"]}
activity = read("activity_annual.parquet").set_index(KEY)
probs = read("paired_predictions.parquet", OLD)
paper = read("paper_results.csv", OUT)
assert len(paper) == 60
individual = []
audit = []
loss_checks = []


def model(y, X, groups, w=None):
    x = np.asarray(X, dtype=float)
    a = np.asarray(y, dtype=float)
    assert np.linalg.matrix_rank(x) == x.shape[1]
    engine = sm.WLS(a, x, weights=np.asarray(w)) if w is not None else sm.OLS(a, x)
    fit = engine.fit(
        cov_type="cluster",
        cov_kwds={"groups": np.array(groups), "use_correction": True, "df_correction": True},
        use_t=True,
    )

    def contrast(c):
        v = fit.t_test(c)
        lo, hi = v.conf_int()[0]
        return dict(
            estimate=float(v.effect.item()), se=float(v.sd.item()), lo=lo, hi=hi, p=float(v.pvalue)
        )

    return contrast


def single(y, g):
    return model(y, np.ones((len(y), 1)), g)(np.ones(1))


def compare(r, d, vals, groups, info, aux=None):
    assert len(d) == r.n and d.UNITID.nunique() == r.schools and d[r.cluster].nunique() == r.clusters
    assert r.start == d.year.min() and r.end == d.year.max()
    assert not d.duplicated(KEY).any()
    if groups is not None:
        for j, items in enumerate(groups):
            for k in ["estimate", "se", "lo", "hi"]:
                vals["g" + str(j) + "_" + k] = items[k]
    err = {}
    for k, v in vals.items():
        ref = float(getattr(r, k))
        err[k] = abs(v - ref)
        assert np.isclose(v, ref, atol=0 if k == "p" else 5e-9, rtol=5e-8), (r.id, r.spec, k, v, ref)
    audit.append(
        dict(
            id=r.id,
            spec=r.spec,
            n=len(d),
            schools=d.UNITID.nunique(),
            checked=len(vals),
            max_abs=max(err.values()),
            relative_p=abs(1 - vals["p"] / r.p),
            **vals,
        )
    )
    x = pd.DataFrame(info, index=d.index)
    if "w" not in x:
        x["w"] = 1.0
    x["UNITID"] = d.UNITID
    x["year"] = d.year
    x["id"] = r.id
    x["spec"] = r.spec
    individual.append(x)


def t_level(a, g, groups, z, w=None):
    X = np.column_stack([np.ones(len(g)), g, z])
    estimator = model(a, X, groups, w)
    diff = np.zeros(X.shape[1])
    diff[1] = 1
    lo = np.average(X, axis=0, weights=w)
    lo[1] = 0
    return estimator(diff), [estimator(lo), estimator(lo + diff)]


def ratio_ci(r, d, x, y):
    # x/y on the same sample. x,y are paired means in this function.
    n = d.UNITID.nunique()
    m = np.array([np.mean(x), np.mean(y)])
    psi = pd.DataFrame({"x": x, "y": y, "school": d.UNITID})
    psi[["x", "y"]] -= m
    cov = psi.groupby("school").sum().cov().to_numpy() * n / (len(d) ** 2)
    z = m[0] / m[1]
    a = stats.t.isf(0.025, n - 1) ** 2
    coef = np.outer(m, m) - cov * a
    roots = np.sort(np.roots([coef[1, 1], -2 * coef[0, 1], coef[0, 0]]))
    assert np.isreal(roots).all() and roots[0] < z < roots[1]
    slope = np.array([1.0, -z]) / m[1]
    return z, np.sqrt(slope @ cov @ slope), roots[0], roots[1]


def forecast(r):
    d = probs[(probs.scenario == r.spec) & probs.scorable].copy()
    losses = []
    for k in range(2):
        p = d["p" + str(k)]
        losses.append(-np.log(p.where(d.y.eq(1), 1 - p)))
    left, right = losses
    gain = left - right
    z, se, lo, hi = ratio_ci(r, d, gain, left)
    lower = single(gain + 0.01 * left, d.UNITID)
    upper = single(gain - 0.01 * left, d.UNITID)
    assert lower["estimate"] > 0 > upper["estimate"]
    p = max(lower["p"] / 2, upper["p"] / 2)
    v = dict(estimate=100 * z, se=100 * se, lo=100 * lo, hi=100 * hi, p=p)
    g = [single(a, d.UNITID) for a in losses]
    compare(r, d, v, g, dict(value0=left, value1=right, label=d.y, outcome=gain))
    for j in [0, 1]:
        ap = average_precision_score(d.y, d["p" + str(j)])

        loss_checks.append(
            dict(
                spec=r.spec,
                arm=j,
                n=len(d),
                events=int(d.y.sum()),
                ap=ap,
                loss=losses[j].mean(),
                brier=((d.y - d["p" + str(j)]) ** 2).mean(),
            )
        )


def dum(d, k):
    return pd.get_dummies(d[k].astype(str), drop_first=True, dtype=float)


def adjusters(d):
    items = [
        np.log(d.F),
        np.log(d.S),
        d.N / d.F,
        d.K / d.F,
        d.PT / (d.F + d.PT),
        np.log(d.F) - np.log(d.F_lag),
        np.log(d.S) - np.log(d.S_lag),
        d.N / d.F - d.N_lag / d.F_lag,
        np.arcsinh(d.tuition / (1000 * d.S)),
        np.arcsinh(d.instruction / (1000 * d.F)),
        np.arcsinh(d.state / (1000 * d.S)),
    ]
    for c in ("tuition", "state", "instruction"):
        x = d[c]
        y = d[c + "_lag"]
        items.append((2 * (x - y) / (abs(x) + abs(y))).fillna(0))
    items += [d.MEDICAL == 1, d.SECTOR == 2, dum(d, "year"), dum(d, "OBEREG")]
    a = np.column_stack(items).astype(float)
    return a[:, np.ptp(a, axis=0) > 0]


def hires(d, g, yrs):
    if g == "J":
        return hires(d, "T", yrs) + hires(d, "K", yrs)
    if g == "AL":
        return hires(d, "annual", yrs) + hires(d, "short", yrs)
    return sum(d["H_" + g + "_" + str(h)] for h in range(1, yrs + 1)) / yrs


def cohort(strict=False):
    t = study
    k = 100 if strict else 98
    return t[(100 * t.S_2 >= k * t.S) & (100 * t.S_3 >= k * t.S) & t.year.ge(2017)].copy()


def process(r):
    s = r.spec
    d = cohort(s == "strict")
    years = 2 if s == "two_year" else 3
    for h in range(1, years + 1):
        d = d[d["H_F_" + str(h)].notna()]
    if s in ["large20", "large"]:
        n = 20 if s == "large20" else 10
        d = d[(d.F >= 100) & (d.N >= n) & (d["T"] + d.K >= n)]
    if s == "bounded":
        d = d[(d.S_2 * 100 <= d.S * 105) & (d.S_3 * 100 <= d.S * 105)]
    if r.id in ["II4", "II7"]:
        d = d[(d.F_2 * 100 <= 95 * d.F) & (d.F_3 * 100 <= 95 * d.F)].copy()
        if r.id == "II4":
            d = d[(d.N >= 10) & (d["T"] + d.K >= 10)]
        else:
            d = d[(hires(d, "N", years) * years).round(5) >= (20 if s == "twenty" else 10)]
    if r.id == "II5":
        d = d[d.year.ge(2018) & d.H_F.notna()].copy()
        if s == "two_pre":
            d = d[d.year.ge(2019)].copy()
            eq = annual.set_index(KEY).H_F
            d["extra"] = [eq.get((i, y - 1), np.nan) for i, y in zip(d.UNITID, d.year)]
            d = d[d.extra.notna()]
    x = 10 * (d.annual + d.short) / d.N
    y = ((d.F_2 * 100 <= 95 * d.F) & (d.F_3 * 100 <= 95 * d.F)).astype(float)
    assert int(y.sum()) == r.events and np.allclose(y, d.Y)
    Z = adjusters(d)
    if r.id == "II4":
        a = 100 * hires(d, "N", years) / d.N
        b = 100 * hires(d, "J", years) / (d["T"] + d.K)
        v = single(a - b, d.UNITID)
        group = [single(k, d.UNITID) for k in (b, a)]
        info = dict(outcome=a - b, value0=b, value1=a)
    elif r.id == "II7":
        a = 100 * hires(d, "AL", 3) / hires(d, "N", 3)
        X = np.column_stack([np.ones(len(y)), x, Z])
        v = model(a, X, d.UNITID)(np.eye(X.shape[1])[1])
        group = None
        info = dict(outcome=a, exposure=x)
    else:
        if r.id in ("II1", "II2", "II3"):
            a = 100 * hires(d, r.test[-1], years) / d.F
        elif r.id == "II5":
            pre = (d.H_F + d.extra) / 2 if s == "two_pre" else d.H_F
            a = 100 * (hires(d, "F", 3) - pre) / d.F
        elif r.id == "II6":
            a = 100 * (hires(d, "AL", years) - hires(d, "other", years)) / d.F
        else:
            raise AssertionError(r)
        v, group = t_level(a, y, d.UNITID, np.column_stack((Z, x)))
        info = dict(outcome=a, label=y)
        assert int(sum(y)) == r.n1 and len(y) - sum(y) == r.n0
    compare(r, d, v, group, info)


def matched(r):
    s = r.spec
    pool = "IIIc" if r.id == "III5" else "III"
    label = "pt_share" if r.id in ("III3", "III4") else r.test
    raw = weights[pool]
    a = raw[(raw.spec == s) & (raw.outcome == label) & raw.w.gt(0)]
    d = a.merge(study, on=KEY + ["STABBR", "SECTOR"], how="inner", validate="1:1")
    t = (d.F_2 * 100 <= 95 * d.F) & (d.F_3 * 100 <= 95 * d.F)
    assert t.eq(d.Y).all() and int(t.sum()) == r.n1 and (~t).sum() == r.n0
    assert ((d.F_2[~t] * 100 > 95 * d.F[~t]) & (d.F_3[~t] * 100 > 95 * d.F[~t])).all()
    assert np.minimum(100 * d.S_2 / d.S, 100 * d.S_3 / d.S).ge(100 if s == "strict" else 98).all()
    assert np.allclose(d.groupby(["year", "SECTOR", "Y"]).w.sum().unstack().diff(axis=1).iloc[:, 1], 0)
    v0 = d.PT
    u0 = d.all_FT
    samples = []
    for h in [2, 3]:
        tag = "_" + str(h)
        v = d["PT" + tag]
        u = d["all_FT" + tag]
        if r.id == "III1":
            change = d["STUFACR" + tag] - d.STUFACR
        elif r.id == "III2":
            change = 100 * (v / (v + 3 * u) - v0 / (v0 + 3 * u0))
        elif r.id == "III3":
            change = (
                150 * (u0 - u) * (v / ((3 * u + v) * (3 * u0 + v)) + v0 / ((3 * u + v0) * (3 * u0 + v0)))
            )
        elif r.id == "III4":
            change = 100 * (d.N / d.F - d["N" + tag] / d["F" + tag])
        elif r.id == "III5":

            def raw(h):
                ids = pd.MultiIndex.from_arrays([d.UNITID, d.year + h])
                x = activity.loc[ids].reset_index(drop=True)
                return x.vol / (x.all_FT + x.PT / 3.0)

            change = 100 * np.log(raw(h) / raw(0))
        else:
            raise AssertionError(r)
        samples.append(change)
    delta = sum(samples) * 0.5
    z = pd.get_dummies(d.year.astype(str) + "-" + d.SECTOR.astype(str), drop_first=True, dtype=float)
    vals, g = t_level(delta, t, d.UNITID, z, d.w)
    compare(r, d, vals, g, dict(outcome=delta, w=d.w, label=t.astype(int)))


def levels(r):
    d = cohort(r.spec == "strict")
    for j in [1, 2, 3]:
        d = d[d["H_F_" + str(j)].notna()]
    size = 20 if r.spec == "min20" else 10
    d = d[(d.N >= size) & (d["T"] + d.K >= size)].copy()
    if r.id == "IV1":
        cc = "CCBASIC" if r.spec == "definition" else "CC"
        d = d[d[cc] > 0].copy()
        grp = d[cc].isin([15, 16, 17])
    else:
        grp = d.SECTOR == 2
    var = 100 * (hires(d, "N", 3) / d.N - hires(d, "J", 3) / (d["T"] + d.K))
    raw, g = t_level(var, grp, d[r.cluster], dum(d, "year"))
    assert grp.sum() == r.n1 and (~grp).sum() == r.n0
    compare(r, d, raw, g, dict(outcome=var, label=grp.astype(int)))


def main():
    for r in paper.itertuples():
        if r.family == "I":
            forecast(r)
        elif r.family.startswith("III"):
            matched(r)
        elif r.family.startswith("II"):
            process(r)
        else:
            levels(r)
        if r.role == "main":
            print(r.id, r.test, r.n, flush=True)
    a = write(audit, "audit_estimates.csv")
    write(loss_checks, "audit_forecasts.csv")
    check = write(pd.concat(individual, ignore_index=True), "paper_samples.parquet")
    assert not check.duplicated(["id", "spec", *KEY]).any() and check.outcome.notna().all()
    print(
        "Models:",
        len(a),
        "contrasts and diagnostics:",
        a.checked.sum(),
        "max abs",
        a.max_abs.max(),
        "max p relative err",
        a.relative_p.max(),
        "sample memberships",
        len(check),
    )


if __name__ == "__main__":
    main()
