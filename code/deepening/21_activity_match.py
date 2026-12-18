"""Blind-to-change matching for the supplementary annual activity outcomes."""

from matching import *

tests = ["credit_per_staff", "credit_all", "credit_per_student"]


def panel():
    a = read("activity.parquet")
    d = data()
    r = d.merge(a, on=KEY, how="left", validate="1:1")
    assert r[KEY].equals(a[KEY])
    return r


def build(d):
    for test in tests:
        for spec in ["main", *CHECKS] if test == "credit_per_staff" else ["main"]:
            yield solve(d[d.same_calendar], test, spec)


def main():
    a = list(build(panel()))
    reports, covs, w, edges = zip(*a)
    out = write(reports, "IIIc_support.csv")
    write(pd.concat(covs, ignore_index=True), "IIIc_balance.csv")
    write(pd.concat(w, ignore_index=True), "IIIc_weights.parquet")
    write(pd.concat(edges, ignore_index=True), "IIIc_pairs.parquet")
    print(
        out[
            [
                "outcome",
                "spec",
                "n_T",
                "n_C",
                "schools",
                "no_match",
                "max_initial",
                "max_final",
                "ess_C_sch",
                "max_control_pct",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
