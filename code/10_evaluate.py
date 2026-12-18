"""After forecasts have been saved, link labels and report identical paired estimands for all checks."""

import json
from inference import *

PAIRS = [
    ("main", "main", "p_none", "p_split", "Y"),
    ("merged", "main", "p_none", "p_merged", "Y"),
    ("enrollment100", "enrollment100", "p_none", "p_split", "Y_strict"),
    ("faculty100", "faculty100", "p_none", "p_split", "Y"),
    ("EBM", "classic", "p_EBM_none", "p_EBM_split", "Y"),
]


def load_predictions():
    manifest = json.loads((PRED / "forecasts.json").read_text())
    assert manifest["training_file_sha"] == sha(OUT / "cohort.parquet") and manifest["input_sha"] == sha(
        OUT / "baseline.parquet"
    )
    for filename, wanted in manifest["issued"].items():
        assert sha(PRED / filename) == wanted
    long = (
        pd.read_parquet(OUT / "cohort.parquet", filters=[("year", ">=", 2018)])
        .sort_values(["year", "UNITID"])
        .reset_index(drop=True)
    )
    main = long.merge(
        pd.read_parquet(PRED / "issued_main.parquet"), on=KEY, how="left", validate="one_to_one"
    )
    main = main.merge(
        pd.read_parquet(PRED / "issued_classic.parquet"), on=KEY, how="left", validate="one_to_one"
    )
    assert main.p_split.notna().all() and main.p_EBM_none.notna().all() and len(main) == len(long)
    main.to_parquet(RES / "test_panel.parquet", index=False)
    common = KEY + [
        "F",
        "S",
        "SECTOR",
        "STABBR",
        "scorable",
        "loss_reason",
        "Y",
        "Y_strict",
        "F_event",
        "S_event",
        "S_strict",
    ]
    pairs = {}
    for label, name, p0, p1, y in PAIRS:
        tab = pd.read_parquet(PRED / ("issued_" + name + ".parquet"))
        expected = long.loc[
            long.F >= 100 if label == "faculty100" else long.F >= 50, common
        ].reset_index(drop=True)
        assert expected[KEY].equals(tab[KEY]), label
        t = expected.merge(tab[KEY + [p0, p1]], on=KEY, validate="one_to_one")
        t["y"] = t[y].astype(float)
        t = t.rename(columns={p0: "p0", p1: "p1"})
        t["B0"] = (t.y - t.p0) ** 2
        t["B1"] = (t.y - t.p1) ** 2
        t["D"] = t.B0 - t.B1
        t["scenario"] = label
        assert t.y.notna().eq(t.scorable).all()
        assert (t[["p0", "p1"]].ge(0) & t[["p0", "p1"]].le(1)).all(axis=None)
        pairs[label] = t
    return pairs


def main():
    pairs = load_predictions()
    joined = pd.concat(pairs.values(), ignore_index=True)

    joined.to_parquet(RES / "paired_predictions.parquet", index=False)
    pooled = []
    diagnostics = []
    missing = []
    draws = {}
    for label, frame in pairs.items():
        s = frame.loc[frame.scorable]
        row, boot = paired(s, label, reps=NBOOT)

        draws[label] = boot
        if label != "EBM":
            pooled.append(row)
        else:
            diagnostics.append(row)
        for year in sorted(s.year.unique()):
            diagnostics.append(paired(s[s.year == year], label, str(year), reps=NBOOT)[0])
            if label in ["main", "EBM"]:
                diagnostics.append(paired(s[s.year != year], label, "omit_" + str(year), reps=NBOOT)[0])
        print("linked", label, len(frame), len(s), flush=True)
    final = adjust(pooled)
    save_csv(final, "inference.csv", RES)
    save_csv(pd.DataFrame(diagnostics), "annual_and_ebm.csv", RES)

    np.savez_compressed(RES / "school_bootstrap.npz", **draws)
    print(
        final[
            [
                "scenario",
                "n",
                "schools",
                "events",
                "B0",
                "B1",
                "D",
                "R_pct",
                "boot_R_lo95",
                "boot_R_hi95",
                "p_difference",
                "holm_difference",
                "p_equiv_1",
                "holm_equiv",
                "p_equiv_05",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
