"""Auxiliary estimates, ratios and ledger identities. Check published samples against saved membership keys."""

from support import *
import statsmodels.api as sm

f = importlib.import_module("31_independent")


def get(stem):
    return read(stem + ".csv", OUT)


def keys(df):
    return set(map(tuple, df[KEY].values))


def identities():
    d = f.study
    assert len(d) == 10259 and d.UNITID.nunique() == 1284
    cases = d[d.Y == 1]
    assert (len(cases), cases.UNITID.nunique(), int(d.R.sum()), int(d.steady.sum())) == (
        368,
        254,
        4681,
        3888,
    )
    assert cases.timing.eq("h1").sum() == 188 and cases.timing.notna().all()
    assert d.structure3.all() and d.contract3.all() and d.cross3.all()
    checks = []

    def same(key, a, b, domain=None):
        if domain is not None:
            a, b = a[domain], b[domain]
        error = abs(a - b)
        assert a.notna().equals(b.notna()) and error.max() < 1e-9, (key, error.max())
        checks.append(dict(check=key, n=int(error.count()), max_abs=error.max()))

    for h in ["", "_1", "_2", "_3"]:
        grab = lambda g: d[g + h]
        same("F" + h, grab("F"), grab("J") + grab("N"))
        same("J" + h, grab("J"), grab("T") + grab("K"))
        same("N" + h, grab("N"), grab("annual") + grab("short") + grab("other"))
        if h:
            same("PT" + h, grab("PT"), grab("pt_fac") + grab("pt_nonfac"))
            same("NH" + h, grab("H_F"), grab("H_J") + grab("H_N"), d.hire3)
            same("NH_N" + h, grab("H_N"), grab("H_AL") + grab("H_other"), d.hire3)
        same("O" + h, grab("other"), grab("multi") + grab("indef"), d.year.ge(2016))
        same("DF" + h, grab("D_F"), grab("D_J") + grab("D_N"))
        same("DJ" + h, grab("D_J"), grab("D_T") + grab("D_K"))
        same("DN" + h, grab("D_N"), grab("D_AL") + grab("D_other"))
        same("EN" + h, grab("E_N"), grab("E_AL") + grab("E_other"))
    same("balance_F", d.balance_F, d.balance_N + d.balance_J, d.hire3)
    same("balance_N", d.balance_N, d.balance_AL + d.balance_other, d.hire3)
    write(checks, "audit_identities.csv")


def audit_keys():
    records = []
    v = read("paper_samples.parquet", OUT)
    data = {
        file: read(file + ".parquet", OUT)
        for file in [
            "II_samples",
            "II_follow_samples",
            "II_change_keys",
            "IV_follow_keys",
            "III_weights",
            "IIIc_weights",
        ]
    }
    for g in f.paper.itertuples():
        a = v[v.id.eq(g.id) & v.spec.eq(g.spec)]
        if g.family == "I":
            q = f.probs[(f.probs.scenario == g.spec) & f.probs.scorable]
        if g.family == "IIc":
            b = data["II_samples"]
            q = b[b.test.eq(g.test) & b.spec.eq(g.spec) & b.family.eq("IIc")]
        if g.family == "IId":
            b = data["II_follow_samples"]
            q = b[b.test.eq(g.test) & b.spec.eq(g.spec)]
        if g.family == "IIe":
            b = data["II_change_keys"]
            q = b[b.test.eq(g.test) & b.spec.eq(g.spec)]
        if g.family == "IVc":
            b = data["IV_follow_keys"]
            q = b[(b.group_name + "_" + b.outcome).eq(g.test) & b.spec.eq(g.spec) & b.family.eq("IVc")]
            assert np.allclose(order(a).label, order(q).group)
        if g.family.startswith("III"):
            var = "pt_share" if g.family == "IIIb" else g.test
            b = data["IIIc_weights" if g.family == "IIIc" else "III_weights"]
            q = b[b.spec.eq(g.spec) & b.outcome.eq(var) & b.w.gt(0)]
            assert np.allclose(order(a).w, order(q).w)
        assert len(a) == len(q) == g.n and keys(a) == keys(q)
        records.append(
            dict(
                id=g.id,
                spec=g.spec,
                n=len(a),
                equal_keys=len(keys(q)),
                schools=a.UNITID.nunique(),
                cluster=g.cluster,
                n_clusters=g.clusters,
                first=a.year.min(),
                last=a.year.max(),
            )
        )
    write(records, "audit_memberships.csv")
    return v


def ratio_recheck(v):
    # Independently check the candidate ratio, both endpoints and the implied contrast using
    # WLS score influence, without the production covariance algebra or fitted slopes.
    results = []
    details = get("paper_hire_components")
    for r in f.paper[f.paper.id.isin(["II1", "III3"])].itertuples():
        sch = v[v.id.eq(r.id) & v.spec.eq(r.spec)].copy()
        d = sch.merge(f.study, on=KEY, validate="1:1")
        x = d.label.astype(int).to_numpy()
        if r.id == "II1":
            tab = get("II_account_ratio")
            k = tab[tab.spec == r.spec].iloc[0]
            h = int(k.terminal)
            z = np.column_stack([f.adjusters(d), 10 * (d.annual + d.short) / d.N])
            short = -d.outcome
            total = 100 * (1 - d["F_" + str(h)] / d.F) / h
            points = np.array([k.ratio_pct, k.ratio_lo, k.ratio_hi]) / 100
            for name in ["AL", "other"]:
                obs = 100 * f.hires(d, name, h) / d.F
                diff, groups = f.t_level(obs, x, d.UNITID, z)
                compare = details[
                    details.spec.eq(r.spec.replace("large20", "large")) & details.component.eq(name)
                ]
                if r.spec != "large20":
                    assert len(compare) == 1
                    assert np.allclose(
                        [diff["estimate"], diff["se"], *[w["estimate"] for w in groups]],
                        compare[["estimate", "se", "ref_estimate", "event_estimate"]].iloc[0].to_numpy(),
                    )
            for g, name in [(total, "loss"), (short, "shortfall"), (total - short, "residual")]:
                diff, groups = f.t_level(g, x, d.UNITID, z)
                for m, est in [("gap", diff), ("g0", groups[0]), ("g1", groups[1])]:
                    for item in ["estimate", "se", "lo", "hi"]:
                        assert np.isclose(
                            est[item], k[name + "_" + m + "_" + item], rtol=1e-10, atol=1e-10
                        )
        else:
            tab = get("III_FT_ratio")
            k = tab[tab.spec == r.spec].iloc[0]
            z = pd.get_dummies(
                d.year.astype(str) + "-" + d.SECTOR.astype(str), drop_first=True, dtype=float
            )
            short = d.outcome
            total = (
                v[v.id.eq("III2") & v.spec.eq(r.spec)]
                .set_index(KEY)
                .outcome.reindex(pd.MultiIndex.from_frame(d[KEY]))
                .values
            )
            points = np.array([k.ratio, k.lo, k.hi]) / 100
        X = np.column_stack([np.ones(len(d)), x, z])
        vals = []
        for p in points:
            result = sm.WLS((short - p * total).to_numpy(), X, weights=d.w.to_numpy()).fit(
                cov_type="cluster",
                cov_kwds={"groups": d.UNITID.to_numpy(), "use_correction": True, "df_correction": True},
                use_t=True,
            )
            vals.append(result.tvalues[1])
        critical = stats.t.isf(0.025, d.UNITID.nunique() - 1)
        err = max(abs(np.array(vals) - np.array([0, critical, -critical])))
        assert err < 1e-8
        results.append(
            dict(
                id=r.id,
                spec=r.spec,
                point=100 * points[0],
                lo=100 * points[1],
                hi=100 * points[2],
                max_t_error=err,
            )
        )
    r = f.paper.query("id=='II6' and spec=='large'").iloc[0]
    d = v[v.id.eq("II6") & v.spec.eq("large")].merge(f.study, on=KEY, validate="1:1")
    for name in ["AL", "other"]:
        x = f.hires(d, name, 3) * 100 / d.F
        val, groups = f.t_level(x, d.Y, d.UNITID, np.column_stack([f.adjusters(d), d.Q10]))
        compare = details[details.spec.eq("large") & details.component.eq(name)].iloc[0]
        assert np.allclose(
            [val["estimate"], val["se"], *[w["estimate"] for w in groups]],
            compare[["estimate", "se", "ref_estimate", "event_estimate"]].values.astype(float),
        )
    write(results, "audit_ratios.csv")


def main():
    identities()
    v = audit_keys()
    ratio_recheck(v)
    print("Verified ledger, all published samples, component contrasts, Fieller endpoints.")


if __name__ == "__main__":
    main()
