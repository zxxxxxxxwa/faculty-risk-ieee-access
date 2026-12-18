"""Accounting decomposition and Fieller intervals."""

from models import *

q = importlib.import_module("05_process")


def fieller(A, B, V, n):
    # Test A - r B = 0, invert the joint CR1 covariance. Unbounded cases retained.
    c = stats.t.ppf(0.975, n - 1) ** 2
    a = B**2 - c * V[1, 1]
    b = 2 * (c * V[0, 1] - A * B)
    d = A**2 - c * V[0, 0]
    if a <= 0 or b * b - 4 * a * d < 0:
        return np.nan, np.nan
    return ((-b - np.sqrt(b * b - 4 * a * d)) / (2 * a), (-b + np.sqrt(b * b - 4 * a * d)) / (2 * a))


def account(d, s):
    rec, b = q.run(d, "IIc", "hr_F", s)
    h = 2 if s == "two_year" else 3
    tag = "_12" if h == 2 else ""
    stock = b["D_F_" + str(h)] / h
    hire = -b["hr_F" + tag]
    other = stock - hire
    z = controls(b, ["Q10"])
    V = np.column_stack([np.ones(len(b)), b.Y, z])
    names = ["shortfall", "loss", "residual"]
    out = {}
    vv = []
    for name, y in zip(names, [hire, stock, other]):
        fit, meta = fit_cr(y, V, b.UNITID)
        a = unit(V.shape[1], 1)
        u = fit(a)
        center = V.mean(axis=0)
        center[1] = 0
        for k, p in [("gap", u), ("g0", fit(center)), ("g1", fit(center + a))]:
            out.update(addprefix(p, name + "_" + k + "_"))
        vv.append(u["se"] ** 2)
    B = out["shortfall_gap_estimate"]
    G = out["loss_gap_estimate"]
    assert np.isclose(B, -rec["estimate"]) and np.isclose(out["residual_gap_estimate"], G - B)
    assert np.isclose(rec["se"] ** 2, vv[0])
    cov = (vv[0] + vv[1] - vv[2]) / 2
    C = np.array([[vv[0], cov], [cov, vv[1]]])
    assert np.linalg.eigvalsh(C).min() > -1e-9
    lo, hi = fieller(B, G, C, rec["schools"])
    r = B / G
    v = np.array([1 / G, -B / G**2])
    se = np.sqrt(v @ C @ v)
    return dict(
        spec=s,
        terminal=h,
        **nobs(b),
        events=int(b.Y.sum()),
        **out,
        cov=cov,
        ratio_pct=100 * r,
        ratio_se=100 * se,
        ratio_lo=100 * lo,
        ratio_hi=100 * hi,
        ratio_p=rec["p"] if np.isfinite(lo) else np.nan,
        bounded=np.isfinite(lo),
    )


def within(b, y, controls):
    # Include group fixed effects via demeaning. Adjust residual df for all absorbed effects.
    t = b[b.groupby("UNITID").year.transform("size") >= 2].copy()
    x = pd.concat([t[["Y"]].astype(float), controls.loc[t.index].astype(float)], axis=1)
    X = x - x.groupby(t.UNITID).transform("mean")
    X = X.loc[:, X.abs().max() > 1e-9]
    v = t[y] - t.groupby("UNITID")[y].transform("mean")
    fit, m = fit_cr(v, X, t.UNITID)
    a = fit(unit(len(X.columns), 0))
    n, G, r = m["n"], m["G"], m["rank"]
    se = a["se"] * np.sqrt((n - r) / (n - r - G))
    res = linear_stat(a["estimate"], se, G)
    return t, dict(**res, changed=t.groupby("UNITID").Y.nunique().gt(1).sum(), rank=r + G)


def main():
    d = order(read("study.parquet"))
    rows = [account(d, s) for s in ["main", "two_year", "strict", "large20"]]
    a = write(rows, "II_account_ratio.csv")
    print(
        a[
            [
                "spec",
                "n",
                "shortfall_gap_estimate",
                "loss_gap_estimate",
                "residual_gap_estimate",
                "ratio_pct",
                "ratio_lo",
                "ratio_hi",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
