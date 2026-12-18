"""IIe changes and a disaggregated audit of different within/between estimands.
The school FE parameter pertains to changing window types. It does not identify effects.
"""

from models import *

f = importlib.import_module("23_flow_audit")


def changes(d):
    a = d.loc[d.R & d.hire3 & d.year.ge(2018)].copy()
    lag = read("annual.parquet")[KEY + ["H_" + k for k in "FNJ"]]
    lag["year"] += 1
    a = a.merge(
        lag.rename(columns={"H_" + k: "prior_" + k for k in "FNJ"}), on=KEY, how="left", validate="1:1"
    )
    checks = ["strict", "bounded", "two_pre"]
    rows = []
    keys = []
    parts = []
    for g in "FNJ":
        for s in ["main", *checks] if g == "F" else ["main"]:
            b = sample(a, s if s != "first" else "").copy()
            if s == "steady":
                b = b[b.Y.eq(1) | b.steady]
            if s == "bounded":
                b = b[(100 * b.S_2 <= 105 * b.S) & (100 * b.S_3 <= 105 * b.S)]
            if s.startswith("base"):
                b = b[b.year.eq(2000 + int(s[4:]))]
            if s == "nonoverlap":
                b = b[b.year.isin([2018, 2021])]
            if s == "two_pre":
                b = b[b.year.ge(2019) & b["prior_" + g].notna()]
            b = b.dropna(subset=["H_" + g, "hr_" + g]).copy()
            if s == "first":
                b = b.sort_values(KEY).drop_duplicates("UNITID").copy()
            b["prior"] = 100 * b["H_" + g] / b.F
            if s == "two_pre":
                b["prior"] = 50 * (b["H_" + g] + b["prior_" + g]) / b.F
            b["post"] = b["hr_" + g + ("_12" if s == "two_post" else "")]
            if s == "different_base":
                rates = [
                    100 * b["H_" + g + "_" + str(i)] / b["F_" + str(i)].where(b["F_" + str(i)] > 0)
                    for i in (1, 2, 3)
                ]
                b["post"] = sum(rates) / 3
                b = b.dropna(subset=["post"]).copy()
            b["change"] = b.post - b.prior
            cov = controls(b, ["Q10"])
            cl = "STABBR" if s == "state" else "UNITID"
            w = (
                1 / b.groupby("UNITID").year.transform("size").to_numpy()
                if s == "equal_school"
                else None
            )
            if s == "fixed":
                b, fit = f.within(b, "change", cov)
            else:
                fit = reg(b, "change", "Y", cov, cl, True, w)
                r = []
                for k in ["prior", "post"]:
                    part = reg(b, k, "Y", cov, cl, True, w)
                    parts.append(dict(school_group=g, spec=s, window=k, **nobs(b, cl), **part))
                    r.append(part)
                assert np.isclose(fit["estimate"], r[1]["estimate"] - r[0]["estimate"])
            role = "main" if s == "main" else ("check" if s in checks else "diagnostic")
            test = "change_" + g
            meta = add_meta(
                b, test, s, role, "school_fe" if s == "fixed" else "difference", "IIe", "change", "Y", cl
            )
            rows.append(dict(**meta, **fit))
            keys.append(b[KEY + ["Y", "prior", "post", "change"]].assign(test=test, spec=s))
    tab = adjust(pd.DataFrame(rows), {"IIe": 3})
    write(tab, "II_change.csv")
    write(parts, "II_change_parts.csv")
    write(pd.concat(keys, ignore_index=True), "II_change_keys.parquet")
    print(
        tab[tab.role.ne("diagnostic")][
            ["test", "spec", "n", "events", "estimate", "lo", "hi", "p", "holm"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = order(read("study.parquet"))
    changes(d)


if __name__ == "__main__":
    main()
