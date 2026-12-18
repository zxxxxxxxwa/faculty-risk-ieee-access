"""Exploratory family IId. Test pre-crossing hires, flow composition and track contrasts."""

from models import *

tests = ["pre_cut", "AL_minus_other", "persistence", "mix_gap", "N_minus_J"]


def base():
    d = order(read("study.parquet"))
    a = d[d.R & d.year.ge(2017)].copy()
    a["gF1"] = np.log(a.F_1.where(a.F_1 > 0) / a.F)
    a["gS1"] = np.log(a.S_1.where(a.S_1 > 0) / a.S)
    a["hire0"] = 100 * a.H_F / a.F
    a["pre_cut"] = a.hr_F_1
    a["H_N_sum"] = a.H_N_1 + a.H_N_2 + a.H_N_3
    a["H_AL_sum"] = a.H_AL_1 + a.H_AL_2 + a.H_AL_3
    a["H_annual_sum"] = a.H_annual_1 + a.H_annual_2 + a.H_annual_3
    a["H_other_sum"] = a.H_other_1 + a.H_other_2 + a.H_other_3
    a["persistence"] = 100 * a.H_AL_sum / a.H_N_sum.where(a.H_N_sum > 0)
    a["base_AL"] = 10 * a.Q10
    a["mix_gap"] = a.persistence - a.base_AL
    a["base_annual10"] = 10 * a.annual / (a.N - a.short).where(a.N > a.short)
    a["den_annual"] = a.H_annual_sum + a.H_other_sum
    a["persistence_A"] = 100 * a.H_annual_sum / a.den_annual.where(a.den_annual > 0)
    a["mix_gap_A"] = a.persistence_A - 10 * a.base_annual10
    for suff in ["", "_12"]:
        a["AL_minus_other" + suff] = a["hr_AL" + suff] - a["hr_other" + suff]
        a["N_minus_J" + suff] = a["hr_N" + suff] - a["hr_J" + suff]
        a["annual_minus_other" + suff] = a["hr_annual" + suff] - a["hr_other" + suff]
    a["diff_F3"] = a.D_F_3 / 3
    a["diff_balance"] = a.balance_F / 3
    a["hr_gap"] = -a.hr_F
    return a


def fit(a, test, s):
    diag = s in ["annual_only", "nonmed", "state_cluster", "same", "bounded"]
    role = "main" if s == "main" else ("diagnostic" if diag else "check")
    cl = "STABBR" if s == "state_cluster" else "UNITID"
    b = sample(a, s).copy()
    if s == "bounded":
        b = b.loc[b.S_2.mul(100).le(b.S * 105) & b.S_3.mul(100).le(b.S * 105)]
    suff = "_12" if s == "two_year" else ""
    cols = ["Q10"]
    X = "Y"
    y = test + suff
    if test == "pre_cut":
        b = b[(b.F_1 * 100 > b.F * 95) & b.gS1.notna()]
        cols += ["gF1", "gS1"]
        if s == "prior_hires":
            b = b.loc[b.year.ge(2018)]
            cols += ["hire0"]
    if test in ["AL_minus_other", "N_minus_J"]:
        b = b.dropna(subset=["hr_AL" + suff, "hr_other" + suff])
        if s == "annual_only":
            y = "annual_minus_other"
    if test in ["persistence", "mix_gap"]:
        b = b.loc[b.Y.eq(1) & b.H_N_sum.ge(20 if s == "twenty" else 10)]
        cols = []
        X = "Q10" if test == "persistence" else "mean"
        if s == "annual_only":
            b = b.loc[b.den_annual.ge(10) & b.base_annual10.notna()]
            X = "base_annual10" if test == "persistence" else "mean"
            y = test + "_A"
    b = b.dropna(subset=[y, *cols])
    rec = add_meta(b, test, s, role, "paired_mean" if X == "mean" else "ols", "IId", y, X, cl)
    components = []
    if X == "mean":
        rec.update(mean(b, y, cl))
        for tag, item in [
            ("ref_", b.base_annual10 * 10 if s == "annual_only" else b.base_AL),
            ("event_", b.persistence_A if s == "annual_only" else b.persistence),
        ]:
            rec.update(addprefix(mean(b, item, cl), tag))
    else:
        Z = controls(b, cols)
        rec.update(reg(b, y, X, Z, cl, report_means=(X == "Y")))
        if test in ("AL_minus_other", "N_minus_J"):
            pair = (
                ("N", "J")
                if test == "N_minus_J"
                else ("annual" if s == "annual_only" else "AL", "other")
            )
            for k in pair:
                components.append(
                    dict(
                        family="IId",
                        spec=s,
                        test=test,
                        component=k,
                        **nobs(b, cl),
                        **reg(b, "hr_" + k + suff, X, Z, cl, report_means=True),
                    )
                )
            assert abs(rec["estimate"] - components[0]["estimate"] + components[1]["estimate"]) < 1e-10
    return rec, b, components


def main():
    a = base()
    rows = []
    keys = []
    detail = []
    for test in tests:
        third = (
            "prior_hires"
            if test == "pre_cut"
            else ("twenty" if test in ["persistence", "mix_gap"] else "two_year")
        )
        variants = (
            ["main", "strict", "large", third] if test in ["AL_minus_other", "persistence"] else ["main"]
        )
        for s in variants:
            r, b, co = fit(a, test, s)
            rows.append(r)
            detail.extend(co)
            keys.append(b[KEY].assign(test=test, spec=s))
    z = adjust(pd.DataFrame(rows), {"IId": 5})
    write(z, "II_follow.csv")
    write(pd.concat(keys, ignore_index=True), "II_follow_samples.parquet")
    write(detail, "II_follow_detail.csv")

    print(
        z[z.role != "diagnostic"][
            ["test", "spec", "n", "schools", "estimate", "lo", "hi", "p", "holm"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
