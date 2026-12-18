"""Paired school-cluster inference conditional on the trained rules and four realized cohorts."""

from design import *
from scipy import stats
from scipy.optimize import brentq
from statsmodels.stats.multitest import multipletests

NBOOT = 20000


def holm(values):
    return multipletests(np.asarray(values), method="holm")[1]


def groups(ids):
    _, g = np.unique(ids, return_inverse=True)
    return g, np.bincount(g)


def bootstrap(count, ld, l0, reps=NBOOT, seed=SEED):
    """Resample schools with all of their evaluable rows, not rows or model arms independently."""
    g = len(count)
    rng = np.random.default_rng(seed)
    out = np.empty((reps, 2))
    for start in range(0, reps, 256):
        stop = min(start + 256, reps)
        idx = rng.integers(g, size=(stop - start, g))
        nd = ld[idx].sum(axis=1)
        out[start:stop, 0] = nd / count[idx].sum(axis=1)
        out[start:stop, 1] = nd / l0[idx].sum(axis=1)
    return out


def paired(s, scenario, period="pool", reps=0, seed=SEED, cluster="UNITID"):
    assert s.scorable.all() and not s.duplicated(KEY).any()
    y = s.y.to_numpy(dtype=float)
    p0 = s.p0.to_numpy(dtype=float)
    p1 = s.p1.to_numpy(dtype=float)
    assert np.isfinite(y + p0 + p1).all()
    l0 = (y - p0) ** 2
    l1 = (y - p1) ** 2
    d = l0 - l1
    n = len(y)
    g, count = groups(s[cluster])
    G = len(count)
    df = G - 1
    ld = np.bincount(g, weights=d)
    lb = np.bincount(g, weights=l0)
    md = d.mean()
    b0 = l0.mean()
    r = md / b0

    def se(cluster_totals):
        centered = cluster_totals - count * cluster_totals.sum() / n
        return np.sqrt(G / (G - 1) * np.sum(centered**2)) / n

    sd = se(ld)
    sr = se(ld - r * lb) / b0
    rec = dict(
        scenario=scenario,
        period=period,
        n=n,
        schools=s.UNITID.nunique(),
        clusters=G,
        cluster=cluster,
        events=int(y.sum()),
        prevalence=y.mean(),
        p0_mean=p0.mean(),
        p1_mean=p1.mean(),
        B0=b0,
        B1=l1.mean(),
        D=md,
        R=r,
        R_pct=100 * r,
        se_D=sd,
        se_R=sr,
        t_difference=md / sd,
        p_difference=stats.t.sf(abs(md / sd), df) * 2,
    )

    # Under R = r0 test mean(d-r0*L0)=0. Accounts for randomness in the denominator.
    def test(r0):
        return (md - r0 * b0) / se(ld - r0 * lb)

    for margin, tag in [(0.01, "1"), (0.005, "05")]:
        low = stats.t.sf(test(-margin), df)
        high = stats.t.cdf(test(margin), df)
        rec.update(
            {
                f"t_low_{tag}": test(-margin),
                f"t_high_{tag}": test(margin),
                f"p_low_{tag}": low,
                f"p_high_{tag}": high,
                f"p_equiv_{tag}": max(low, high),
            }
        )
    # Invert the two cluster-score tests. The smallest *open* margin that passes is
    # just above the larger absolute endpoint of the 90% interval.
    for level, quant in [("90", 0.95), ("95", 0.975)]:
        t = stats.t.ppf(quant, df)
        lower = brentq(lambda v: test(v) - t, r - 10, r)
        upper = brentq(lambda v: test(v) + t, r, r + 10)
        rec["score_R_lo" + level] = lower
        rec["score_R_hi" + level] = upper
        if level == "90":
            rec["inf_equiv_margin"] = max(abs(lower), abs(upper))
    assert (rec["p_equiv_1"] < 0.05) == (rec["inf_equiv_margin"] < 0.01)
    draws = None
    if reps:
        draws = bootstrap(count, ld, lb, reps, seed)
        rec["boot_reps"] = reps
        rec["boot_seed"] = seed
        for j, k in enumerate(["D", "R"]):
            lo, q5, mid, q95, hi = np.quantile(draws[:, j], [0.025, 0.05, 0.5, 0.95, 0.975])
            rec.update(
                {
                    f"boot_{k}_lo95": lo,
                    f"boot_{k}_hi95": hi,
                    f"boot_{k}_lo90": q5,
                    f"boot_{k}_hi90": q95,
                    f"boot_{k}_median": mid,
                }
            )
    return rec, draws


def adjust(records):
    table = pd.DataFrame(records)
    assert table.scenario.tolist() == ["main", "merged", "enrollment100", "faculty100"]
    indices = ["p_difference", "p_equiv_1"]
    vals = table[indices].to_numpy()
    adj = np.empty_like(vals)
    adj[0, :] = holm(vals[0, :])
    for j in range(2):
        adj[1:, j] = holm(vals[1:, j])
    table[["holm_difference", "holm_equiv"]] = adj
    table[["holm8_difference", "holm8_equiv"]] = holm(vals.ravel()).reshape(4, 2)
    table["holm4_equiv"] = holm(table.p_equiv_1)
    table["holm4_equiv_strict"] = holm(table.p_equiv_05)
    return table
