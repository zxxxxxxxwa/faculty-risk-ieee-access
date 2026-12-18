"""Compare fresh downstream results to the matching archived observations and estimates."""

import json
import numpy as np
import pandas as pd
from paths import ARCHIVE, WORK, OUT


def read(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, float_precision="round_trip")


def reported(frame, name):
    if name.startswith("III"):
        if "outcome" in frame:
            frame = frame[frame.outcome.isin(["ratio", "pt_share", "credit_per_staff"])]
        elif name == "III_parts.csv":
            frame = frame[frame.test.isin(["FT_component", "PT_component", "FT_first", "FT_last"])]
        else:
            frame = frame[
                frame.test.isin(["ratio", "pt_share", "credit_per_staff"])
                & frame.spec.eq("main")
                & frame.h.isin([1, 2, 3])
            ]
    return frame.reset_index(drop=True)


def compare():
    names = [
        "prediction/" + x
        for x in (
            "paired_predictions.parquet",
            "inference.csv",
            "annual_and_ebm.csv",
            "independent_inference_check.csv",
        )
    ]
    for group in ("analysis", "plot"):
        names.extend(str(x.relative_to(ARCHIVE)) for x in sorted((ARCHIVE / group).iterdir()))
    for name in names:
        expected = read(ARCHIVE / name)
        actual = reported(read(WORK / name), (WORK / name).name)
        pd.testing.assert_frame_equal(
            expected, actual, check_dtype=False, rtol=1e-8, atol=1e-10, obj=name
        )
        for key in ("p", "holm", "holm44", "holm77", "p_difference", "p_equiv_1", "equiv_1", "p_diff"):
            if key in expected:
                np.testing.assert_allclose(
                    expected[key], actual[key], rtol=1e-7, atol=0, equal_nan=True, err_msg=name
                )
        print(name, len(actual))
    reference = json.loads((ARCHIVE / "prediction/bootstrap_recheck.json").read_text())
    audit = json.loads((WORK / "prediction/bootstrap_recheck.json").read_text())
    for key in ["sets", "draws", "score_endpoints"]:
        assert audit[key] == reference[key], key
    for key in ["max_absolute_draw_difference", "max_absolute_score_endpoint_difference"]:
        assert audit[key] <= 1e-10 and reference[key] <= 1e-10, key
    print("Verified", len(names), "result tables and the independent bootstrap audit.")
    with (
        np.load(WORK / "prediction/school_bootstrap.npz") as new,
        np.load(ARCHIVE / "prediction/school_bootstrap.npz") as old,
    ):
        assert set(new.files) == set(old.files)
        for k in old.files:
            np.testing.assert_allclose(old[k], new[k], rtol=1e-10, atol=1e-14)


def coverage():
    d = pd.read_parquet(OUT / "cohort.parquet")
    assert len(d) == 10537 and d.UNITID.nunique() == 1300
    known = d[d.scorable]
    assert len(known) == 10259 and known.UNITID.nunique() == 1284
    assert d.loc[~d.scorable, "Y"].isna().all()
    assert (known.Y == ((known.Fmax * 100 <= 95 * known.F) & (known.Smin * 100 >= 98 * known.S))).all()
    dev = known[known.year <= 2015]
    assert [len(dev), dev.UNITID.nunique(), dev.F_event.sum(), dev.S_event.sum(), dev.Y.sum()] == [
        3438,
        1200,
        504,
        1908,
        107,
    ]
    fold = pd.read_csv(OUT / "development_folds.csv")
    assert fold.groupby("UNITID").fold.nunique().eq(1).all() and fold.fold.nunique() == 5
    ref = json.loads((ARCHIVE / "prediction/coverage.json").read_text())
    for row in ref["training_overlap"]:
        b = row["baseline"]
        g = d[d.year == b]
        seen = g.UNITID.isin(known.loc[known.year <= b - 3, "UNITID"])
        assert row["issued_seen"] == seen.sum() and row["issued_unseen"] == (~seen).sum()
        assert (
            row["scored_seen"] == (seen & g.scorable).sum()
            and row["scored_unseen"] == (~seen & g.scorable).sum()
        )
        assert row["cases_unseen"] == g.loc[~seen, "Y"].sum()
    print("Development event frequencies, rolling overlap and eligibility agree.")


if __name__ == "__main__":
    coverage()
    compare()
