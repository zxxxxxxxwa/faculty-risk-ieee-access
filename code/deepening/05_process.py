"""Steps IIa/IIb/IIc. Main families and no model selection."""

from models import *

A = ["E_N", "E_AL", "front_NJ", "P"]
B = ["early", "E_N", "P", "hr_N"]
C = ["hr_F", "hr_J", "hr_N", "own_NJ"]
ROB = {
    "IIa": ["strict", "large", "first"],
    "IIb": ["strict", "large", "averaged"],
    "IIc": ["two_year", "strict", "large20"],
}
extra = ["nonmed", "same", "state_cluster", "raw_coverage"]


def run(d, fam, t, s):
    b = d.loc[d.R].copy() if (fam == "IIc" or t == "hr_N") else d.loc[d.Y.eq(1)].copy()
    if fam == "IIc" and t == "own_NJ":
        b = b[(b.Y == 1) & b.N.ge(10) & b.J.ge(10)]
    if fam == "IIc" or t == "hr_N":
        b = b.loc[b.year >= 2017]
        if s != "two_year":
            b = b[b.hire3]
    y = t + ("_12" if s == "two_year" else "")
    x = (
        "mean"
        if fam == "IIa" or t == "own_NJ"
        else ("Y" if fam == "IIc" else ("Qavg10" if s == "averaged" else "Q10"))
    )
    role = "main" if s == "main" else ("check" if s in ROB[fam] else "diagnostic")
    needed = [y] + ([] if x == "mean" else [x])
    b = sample(b.dropna(subset=needed), s).copy()
    cl = "STABBR" if s == "state_cluster" else "UNITID"
    model = "paired_mean" if x == "mean" else ("lpm" if y == "early" else "ols")
    rec = add_meta(b, t, s, role, model, fam, y, x, cl)
    if x == "mean":
        rec.update(mean(b, y, cl))
        if t == "own_NJ":
            for g, prefix in [("J", "ref_"), ("N", "event_")]:
                rec.update(addprefix(mean(b, y.replace("NJ", g), cl), prefix))
        elif t in ["E_N", "E_AL", "front_NJ"]:
            if t == "front_NJ":
                a = b.D_N_1 - b.D_N_3 / 3
                r = b.D_J_1 - b.D_J_3 / 3
            else:
                g = t[2:]
                a = b["D_" + g]
                r = b[g] / b.F * b.D_F
            rec.update(addprefix(mean(b, r, cl), "ref_"))
            rec.update(addprefix(mean(b, a, cl), "event_"))
    else:
        plus = (
            ["Q10"]
            if fam == "IIc"
            else (["D_F"] if t in ("E_N", "P") else (["Y"] if t == "hr_N" else []))
        )
        covs = controls(b, plus, state=s == "state_fe")
        rec.update(reg(b, y, x, covs, cl, report_means=x == "Y"))
    if "event_estimate" in rec:
        assert abs(rec["event_estimate"] - rec["ref_estimate"] - rec["estimate"]) < 1e-9
    return rec, b


def main():
    d = order(read("study.parquet"))
    out = []
    keys = []
    for family, tests in [("IIa", A), ("IIb", B), ("IIc", C)]:
        for test in tests:
            specs = ["main"] + (ROB[family] if family == "IIc" else [])
            for s in specs:
                rec, b = run(d, family, test, s)
                out.append(rec)
                keys.append(b[KEY].assign(family=family, test=test, spec=s))
    z = adjust(pd.DataFrame(out), {"IIa": 4, "IIb": 4, "IIc": 4})
    write(z, "II_estimates.csv")
    write(pd.concat(keys, ignore_index=True), "II_samples.parquet")
    print(
        z.loc[
            z.role.eq("main"),
            ["family", "test", "n", "schools", "estimate", "se", "lo", "hi", "p", "holm"],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
