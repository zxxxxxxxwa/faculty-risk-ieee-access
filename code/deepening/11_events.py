"""Matched event-time contrasts. No identification of exogenous staffing interventions.
Estimate by weighted changes with exact baseline year X sector effects. Reuse collapsed.
"""

from matching import *


def matched(d, ww, y, s):
    weights = ww[(ww.outcome == y) & (ww.spec == s) & ww.w.gt(0)][
        KEY + ["w", "status", "SECTOR", "STABBR", "block", "prior"]
    ]
    b = d.merge(weights, on=KEY + ["SECTOR", "STABBR", "block"], how="inner", validate="1:1")
    assert len(b) == len(weights) and b.status.eq(b.Y).all() and (b.Y.eq(1) | b.steady).all()
    return b


def contrast(b, y, cl="UNITID", weight="w"):
    # Weighted stratum proportions are exactly the same across groups.
    # Use a centered block basis: fitted intercepts represent group changes.
    z = b.copy()
    z["v"] = np.asarray(y, dtype=float)
    z = z[z.v.notna() & z[weight].gt(0)].copy()
    unbalanced = len(b) != len(z)
    if unbalanced:
        a = z.groupby(["block", "Y"])[weight].transform("sum")
        mass = z[z.Y.eq(1)].groupby("block")[weight].sum()
        has = z[z.Y.eq(0)].block.unique()
        keep = z.block.isin(has) & z.block.isin(mass.index)
        z[weight] = z[weight] * z.block.map(mass) / a
        z = z.loc[keep].copy()
    assert len(z) > 0
    t = z.Y.eq(1)
    assert np.allclose(z[t].groupby("block")[weight].sum(), z[~t].groupby("block")[weight].sum())
    w = z[weight].to_numpy()
    controls = dummies(z, ["block"]).to_numpy()
    controls -= np.average(controls, weights=w, axis=0)
    X = np.column_stack([np.ones(len(z)), t.astype(float), controls])
    fit, diag = fit_cr(z.v, X, z[cl], w)
    assert diag["rank"] == X.shape[1]
    a = unit(X.shape[1], 0)
    s = unit(X.shape[1], 1)
    rec = dict(
        **nobs(z, cl),
        n_T=int(t.sum()),
        n_C=int((~t).sum()),
        schools_T=z.loc[t, "UNITID"].nunique(),
        schools_C=z.loc[~t, "UNITID"].nunique(),
        partial=unbalanced,
        cluster=cl,
        **fit(s),
        **addprefix(fit(a), "C_"),
        **addprefix(fit(a + s), "T_"),
    )
    assert np.allclose(
        [rec["T_estimate"], rec["C_estimate"]],
        [np.average(z.v[t], weights=w[t]), np.average(z.v[~t], weights=w[~t])],
    )
    assert np.isclose(rec["estimate"], rec["T_estimate"] - rec["C_estimate"])
    return rec


def values(b, y, s):
    field = endpoint(y, s)
    h, k = offsets(y)
    if y not in MAIN:
        raise ValueError(y)
    v = b[field]
    out = {}
    for j in list(range(-3, 0)) + list(range(1, k + 1)):
        out[j] = b[field + "_" + str(j)] - v
    return v, out, (out[h] + out[k]) / 2


def main():
    d = data()
    weights = read("III_weights.parquet", OUT)
    report = read("III_support.csv", OUT)
    assert report.loc[report.spec.ne("extra_leads"), "max_final"].le(0.1).all()
    assert report.loc[report.spec.eq("lead_pool"), "max_final"].le(0.1).all()
    result = []
    paths = []
    annual = []
    other = []
    samples = []
    contrast_checks = []
    for y, s in roster():
        b = matched(d, weights, y, s)
        init, changes, v = values(b, y, s)
        assert v.notna().all()
        role = "main" if s == "main" else ("check" if s in CHECKS else "diagnostic")
        kv = dict(family="III", test=y, spec=s, role=role)
        r = contrast(b, v)
        result.append(dict(**kv, **r))
        meta = b[KEY + ["w", "Y", "block", "SECTOR", "STABBR"]].copy()
        meta["base"] = init
        meta["delta"] = v
        meta["post"] = init + v
        meta["outcome"] = y
        meta["spec"] = s
        samples.append(meta)
        if s == "main":
            contrast_checks.append(dict(test=y, spec="state_cluster", **contrast(b, v, "STABBR")))
            contrast_checks.append(dict(test=y, spec="pre_tilt", **contrast(b, v, weight="prior")))
        for j, delta in changes.items():
            # Sparse leads before 2012 may lack some matched controls. Rebalance block mass only.
            if delta.notna().sum() < 10 or b.loc[delta.notna(), "Y"].nunique() < 2:
                continue
            line = contrast(b, delta)
            paths.append(
                dict(
                    **kv,
                    h=j,
                    cohort_rel=j - 6 if y == "grad" else (j - 1 if y == "retention" else j),
                    match_variable=j == -1,
                    post_window=j in offsets(y),
                    **line,
                )
            )
    z = adjust(pd.DataFrame(result), {"III": 4})
    write(z, "III_estimates.csv")
    write(paths, "III_event_paths.csv")

    write(contrast_checks, "III_diagnostics.csv")

    write(pd.concat(samples, ignore_index=True), "III_changes.parquet")
    print(
        z.loc[
            z.role.ne("diagnostic"),
            [
                "test",
                "spec",
                "n_T",
                "n_C",
                "schools",
                "T_estimate",
                "C_estimate",
                "estimate",
                "se",
                "lo",
                "hi",
                "p",
                "holm",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
