"""Log-loss score intervals and the companion test in the two-test Holm family."""

from support import *
from scipy.optimize import brentq

SPECS = ["main", "merged", "enrollment100", "faculty100"]


def select(d):
    d = d.copy()
    for j in [0, 1]:
        ordered = d.sort_values(["year", "p" + str(j), "UNITID"], ascending=[True, False, True])
        d["rank" + str(j)] = ordered.groupby("year").cumcount() + 1
        n = d.groupby("year").UNITID.transform("size")
        d["sel" + str(j)] = (d["rank" + str(j)] <= (n + 9) // 10).astype(int)
    return d


def losses(y, p):
    return np.where(y == 1, -np.log(p), -np.log1p(-p)), (y - p) ** 2


def pair(s, m):
    y = s.y.to_numpy()
    l0 = losses(y, s.p0.to_numpy())[m]
    l1 = losses(y, s.p1.to_numpy())[m]
    d = l0 - l1
    r = d.mean() / l0.mean()
    group = cluster_sums(np.column_stack((d - d.mean(), l0 - l0.mean())), s.UNITID)
    n, G = len(d), len(group)

    def se(z):
        influence = group[:, 0] - z * group[:, 1]
        return np.linalg.norm(influence) / n * np.sqrt(G / (G - 1))

    def t(z):
        return (d.mean() - z * l0.mean()) / se(z)

    def bounds(q):
        c = stats.t.ppf(q, G - 1)
        return brentq(lambda z: t(z) - c, r - 10, r), brentq(lambda z: t(z) + c, r, r + 10)

    lo, hi = bounds(0.975)
    lo90, hi90 = bounds(0.95)
    z = dict(
        L0=l0.mean(),
        L1=l1.mean(),
        difference=d.mean(),
        difference_se=se(0),
        p_diff=2 * stats.t.sf(abs(t(0)), G - 1),
        improve_pct=100 * r,
        se=100 * se(r) / l0.mean(),
        lo=100 * lo,
        hi=100 * hi,
        lo90=100 * lo90,
        hi90=100 * hi90,
        min_margin_pct=100 * max(-lo90, hi90),
    )
    for label, margin in [("1", 0.01), ("05", 0.005)]:
        left = stats.t.sf(t(-margin), G - 1)
        right = stats.t.cdf(t(margin), G - 1)
        z.update({"left_" + label: left, "right_" + label: right, "equiv_" + label: max(left, right)})
    assert (z["equiv_1"] < 0.05) == (z["min_margin_pct"] < 1.0)
    return z


def high(s, j):
    top = s["sel" + str(j)].to_numpy()
    X = np.column_stack([np.ones(len(s)), top, dummies(s, ["year"])])
    con, meta = fit_cr(100 * s.y, X, s.UNITID)
    r = con(unit(X.shape[1], 1))
    avg = X.mean(axis=0)
    avg[1] = 0
    lo = con(avg)
    hi = con(avg + unit(X.shape[1], 1))
    assert abs(hi["estimate"] - lo["estimate"] - r["estimate"]) < 1e-9
    z = s[top == 1]
    rest = s[top == 0]
    row = dict(
        arm=j,
        **addprefix(lo, "rest_std_"),
        **addprefix(hi, "sel_std_"),
        selected=len(z),
        TP=int(z.y.sum()),
        rest=len(rest),
        TP_rest=int(rest.y.sum()),
        ppv=z.y.mean(),
        rest_rate=rest.y.mean(),
        **r,
    )
    return row


def main():
    d = read("paired_predictions.parquet", OLD)
    scores = []
    risk = []
    for scenario in SPECS:
        o = select(order(d[d.scenario == scenario]))
        for name, g in [("pool", o), *list(o.groupby("year"))]:
            s = g[g.scorable]
            kv = dict(
                scenario=scenario,
                period=name,
                eligible=len(g),
                events=int(s.y.sum()),
                rate=s.y.mean(),
                quota=g.sel0.sum(),
                overlap=(g.sel0 * g.sel1).sum(),
                **nobs(s),
            )
            scores.append(dict(**kv, loss="log", **pair(s, 0)))
            if name == "pool":
                risk.append(dict(**kv, **high(s, 1)))
    t = write(scores, "I_scores.csv")
    h = pd.DataFrame(risk)
    row = t[(t.period == "pool") & (t.loss == "log")].set_index("scenario")
    other = h[(h.period == "pool") & (h.arm == 1)].set_index("scenario")
    main = []
    for i, name in enumerate(SPECS[:4]):
        a = row.loc[name]
        b = other.loc[name]
        kw = dict(
            family="I",
            spec=name,
            role="main" if i == 0 else "check",
            n=a.n,
            schools=a.schools,
            events=a.events,
        )
        main.append(
            dict(
                **kw,
                test="log_equivalence",
                estimate=a.improve_pct,
                se=a.se,
                lo=a.lo,
                hi=a.hi,
                p=a.equiv_1,
            )
        )
        main.append(
            dict(**kw, test="high_vs_rest", estimate=b.estimate, se=b.se, lo=b.lo, hi=b.hi, p=b.p)
        )
    out = pd.DataFrame(main)
    out["holm"] = out.groupby("spec").p.transform(holm)
    out["holm_all8"] = holm(out.p)
    write(out, "I_primary.csv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
