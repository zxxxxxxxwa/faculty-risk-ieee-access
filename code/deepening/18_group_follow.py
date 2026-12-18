"""Exploratory tests introduced after the proxy and composition diagnoses.
One estimate per group x outcome, with direct contrasts and both uncertainty intervals.
"""

from groups import *


def run(d, fam, g, y, s):
    label = (
        dict(private="private", phd="phd_old", public_law="law_ban", small_dep="small_dep_alt")[g]
        if s == "definition"
        else g
    )
    cl = (
        "STABBR"
        if g == "public_law" or (s == "definition" and g == "private") or s == "state"
        else "UNITID"
    )
    b = sample(d, s).dropna(subset=[label]).copy()
    b["group"] = b[label].astype(float)
    if fam == "IVc":
        b = b[b.R & b.hire3].copy()
        limit = 20 if s == "min20" else 10
        if y == "own_NJ":
            b = b[b.N.ge(limit) & b.J.ge(limit)]
        else:
            b = b[b.hN.ge(limit)]
    if s == "early":
        b = b[b.year.le(2017)] if fam == "IVd" else b[b.year.le(2018)]
    if s == "late":
        b = b[b.year.ge(2018)] if fam == "IVd" else b[b.year.ge(2019)]
    if s == "bounded":
        b = b[(100 * b.S_2 <= 105 * b.S) & (100 * b.S_3 <= 105 * b.S)]
    b = b.dropna(subset=[y])
    role = (
        "main"
        if s == "main"
        else (
            "check" if s in ["strict", "min20", "large", "definition", "equal_school"] else "diagnostic"
        )
    )
    w = (1 / b.groupby("UNITID").year.transform("size")).to_numpy() if s == "equal_school" else None
    if y == "hire_slope":
        Z = controls(b, ["Y"], omit=["private"] if g == "private" else [])
        fit = diff(b, y, Z, cl)
    else:
        Z = dummies(b, ["year"])
        fit = level(b, y, Z, cl, w)
    return dict(
        family=fam,
        test=g + "_" + y,
        group_name=g,
        outcome=y,
        spec=s,
        role=role,
        **stats_meta(b, cl),
        **fit,
    ), b[KEY + ["group"]].assign(family=fam, group_name=g, outcome=y, spec=s)


def main():
    a = load()
    a["hN"] = a.H_N_1 + a.H_N_2 + a.H_N_3
    a["hire_mix"] = 100 * (a.H_AL_1 + a.H_AL_2 + a.H_AL_3) / a.hN.where(a.hN > 0)
    a["hire_slope"] = a.hire_mix
    a["all_AL"] = a.AL.eq(a.N).astype(float) * 100
    a["pctQ"] = a.Q10 * 10
    output = []
    keys = []
    for label, tests, checks in [
        ("IVc", ["hire_mix", "hire_slope", "own_NJ"], ["strict", "min20", "definition", "bounded"]),
        ("IVd", ["pctQ", "all_AL", "prob"], ["equal_school", "large", "definition"]),
    ]:
        for g in GROUPS:
            for test in tests:
                for s in (
                    ["main", "strict", "min20", "definition"]
                    if test == "own_NJ" and g in ["private", "phd"]
                    else ["main"]
                ):
                    r, b = run(a, label, g, test, s)
                    output.append(r)
                    keys.append(b)
    t = adjust(pd.DataFrame(output), {"IVc": 12, "IVd": 12})
    write(t, "IV_follow.csv")
    write(pd.concat(keys, ignore_index=True), "IV_follow_keys.parquet")
    main = pd.concat([read("IV_estimates.csv", OUT), t], ignore_index=True)
    main = main[main.role == "main"].copy()
    assert len(main) == 44
    main["holm44"] = holm(main.p)
    write(main, "IV_all.csv")
    print(
        main[main.family.isin(["IVc", "IVd"])][
            [
                "family",
                "test",
                "n0",
                "n1",
                "g0_estimate",
                "g1_estimate",
                "estimate",
                "p",
                "holm",
                "holm44",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
