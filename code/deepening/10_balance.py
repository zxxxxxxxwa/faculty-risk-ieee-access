"""Inspect support and covariate balance before computing matched outcomes."""

from matching import *


def main():
    df = data()
    sets = []
    for y, spec in roster():
        result = solve(df, y, spec)
        sets.append(result)
        r = result[0]
        print(
            y,
            spec,
            "T",
            r["n_T"],
            "C",
            r["n_C"],
            "SMD",
            round(r["max_initial"], 3),
            round(r["max_final"], 3),
            "ESS",
            round(r["ess_C_sch"]),
            "max percent",
            round(r["max_control_pct"], 2),
            flush=True,
        )
    reports, bals, weights, edges = zip(*sets)
    write(reports, "III_support.csv")
    write(pd.concat(bals, ignore_index=True), "III_balance.csv")
    write(pd.concat(weights, ignore_index=True), "III_weights.parquet")
    write(pd.concat(edges, ignore_index=True), "III_pairs.parquet")


if __name__ == "__main__":
    main()
