"""Derived point data for Figures 3, 4 and S1 using fixed predictions."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK, OUT, PRED, CODE, ANALYSIS as DEEP, RES as EARLY

DATA = WORK / "plot"


def store(df, output):
    df.to_csv(DATA / output, index=False)


def contract_and_pair_samples():
    sample_path = DEEP / "paper_samples.parquet"
    study_path = OUT / "deepening/study.parquet"
    sample = pd.read_parquet(sample_path).query("spec == 'main'")
    ii7 = sample.query("id == 'II7'")[["UNITID", "year", "exposure", "outcome"]]
    sys.path.insert(0, str(CODE / "deepening"))
    from models import controls

    base = pd.read_parquet(study_path)
    design_rows = ii7.merge(base, on=["UNITID", "year"], validate="1:1")
    design = np.column_stack([np.ones(len(design_rows)), controls(design_rows)]).astype(float)
    xy = design_rows[["exposure", "outcome"]].to_numpy()
    residuals = xy - design @ np.linalg.lstsq(design, xy, rcond=None)[0]
    points = ii7.copy()
    points["baseline_pct"] = 10 * xy[:, 0]
    points["hired_pct"] = xy[:, 1]
    points["baseline_resid_pp"] = 10 * residuals[:, 0]
    points["hired_resid_pp"] = residuals[:, 1]
    x, y = points.baseline_resid_pp, points.hired_resid_pp
    official = pd.read_csv(DEEP / "paper_results.csv").query("id == 'II7' and role == 'main'").iloc[0]
    assert len(points) == official.n and points.UNITID.nunique() == official.schools
    np.testing.assert_allclose(10 * (x @ y) / (x @ x), official.estimate, rtol=1e-12)
    store(points, "rq3_contract_points.csv")
    pair = sample.query("id == 'II4'")[["UNITID", "year", "value0", "value1", "outcome"]].copy()
    pair.columns = ["UNITID", "year", "tenure_rate", "non_tenure_rate", "rate_difference"]
    np.testing.assert_allclose(pair.non_tenure_rate - pair.tenure_rate, pair.rate_difference, atol=1e-12)
    store(pair, "rq3_paired_rates.csv")


def prediction_diagnostics():
    oot_path = EARLY / "paired_predictions.parquet"
    perf_path = PRED / "oot_performance.csv"
    bin_path = PRED / "calibration_deciles.csv"
    oot = pd.read_parquet(oot_path).query("scenario == 'main' and scorable")
    oot = oot[["UNITID", "year", "y", "p1"]].rename(columns={"p1": "probability"})
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

    rng = np.random.default_rng(631213)
    order = oot.sort_values("probability", ascending=False).reset_index(drop=True)
    y = order.y.to_numpy()
    scores = order.probability.to_numpy()
    index = pd.factorize(order.UNITID, sort=True)[0]
    schools = len(np.unique(index))
    n_reps = 4000
    weights = rng.multinomial(schools, np.full(schools, 1 / schools), size=n_reps)
    ref_bins = pd.read_csv(bin_path).query("period == 'pool' and method == 'DTRF'").sort_values("decile")
    bin_index = np.repeat(np.arange(len(ref_bins)), ref_bins.n.to_numpy()[::-1])
    calibration = []
    for b, row in enumerate(ref_bins.iloc[::-1].itertuples()):
        mask = bin_index == b
        assert mask.sum() == row.n and y[mask].sum() == row.events
        np.testing.assert_allclose(scores[mask].mean(), row.mean_p, rtol=1e-12)
        counts = np.bincount(index[mask], minlength=schools)
        events = np.bincount(index[mask], weights=y[mask], minlength=schools)
        lo, hi = np.quantile((weights @ events) / (weights @ counts), [0.025, 0.975])
        calibration.append(
            dict(
                decile=row.decile,
                n=row.n,
                events=row.events,
                mean_p=row.mean_p,
                observed=row.observed,
                lo=lo,
                hi=hi,
                reps=n_reps,
                seed=631213,
            )
        )
    store(pd.DataFrame(calibration).sort_values("decile"), "rq1_calibration.csv")
    perf = pd.read_csv(perf_path).query("method == 'DTRF'").set_index("period")
    groups = [("pool", np.ones(len(order), dtype=bool))]
    groups += [(str(year), order.year.eq(year).to_numpy()) for year in sorted(oot.year.unique())]
    period_rows = []
    for group, mask in groups:
        yy, pp, ii = y[mask], scores[mask], index[mask]
        errors = (yy - pp) ** 2
        counts = np.bincount(ii, minlength=schools)
        intervals = []
        for values in [errors, yy]:
            total = np.bincount(ii, weights=values, minlength=schools)
            intervals.append(np.quantile((weights @ total) / (weights @ counts), [0.025, 0.975]))
        official = perf.loc[group]
        np.testing.assert_allclose(
            [errors.mean(), roc_auc_score(yy, pp), average_precision_score(yy, pp)],
            official[["Brier", "auc", "AP"]].to_numpy(dtype=float),
            atol=1e-12,
        )
        assert len(yy) == official.n and yy.sum() == official.cases
        period_rows.append(
            dict(
                period=group,
                n=len(yy),
                schools=sum(counts > 0),
                events=yy.sum(),
                prevalence=yy.mean(),
                prevalence_lo=intervals[1][0],
                prevalence_hi=intervals[1][1],
                brier=errors.mean(),
                brier_lo=intervals[0][0],
                brier_hi=intervals[0][1],
                ap=official.AP,
                auc=official.auc,
                reps=n_reps,
                seed=631213,
            )
        )
    store(pd.DataFrame(period_rows), "rq1_dtrf_period.csv")
    # Each resample retains all observations of each sampled school. Group exact
    # score ties before evaluating the weighted rank statistics.
    transitions = np.r_[0, np.flatnonzero(np.diff(scores) != 0) + 1]
    pos = y == 1
    rank_values = []
    for batch in np.array_split(weights, 40):
        row_weights = batch[:, index]
        hits = np.add.reduceat(row_weights * pos, transitions, axis=1)
        total = np.add.reduceat(row_weights, transitions, axis=1)
        negatives = total - hits
        positives_cumulative = np.cumsum(hits, axis=1)
        total_cumulative = np.cumsum(total, axis=1)
        precision_at_threshold = np.divide(
            positives_cumulative,
            total_cumulative,
            out=np.zeros_like(total_cumulative, dtype=float),
            where=total_cumulative > 0,
        )
        ap = np.sum(precision_at_threshold * hits, axis=1) / hits.sum(axis=1)
        negative_below = negatives.sum(axis=1, keepdims=True) - np.cumsum(negatives, axis=1)
        auc = (hits * (negative_below + 0.5 * negatives)).sum(axis=1) / (
            hits.sum(axis=1) * negatives.sum(axis=1)
        )
        if not rank_values:
            np.testing.assert_allclose(
                ap[0], average_precision_score(y, scores, sample_weight=row_weights[0])
            )
            np.testing.assert_allclose(auc[0], roc_auc_score(y, scores, sample_weight=row_weights[0]))
        rank_values.append(np.column_stack([ap, auc]))
    bounds = np.quantile(np.vstack(rank_values), [0.025, 0.975], axis=0)
    pooled = perf.loc["pool"]
    rank = pd.DataFrame(
        {
            "metric": ["AP", "ROC AUC"],
            "estimate": [pooled.AP, pooled.auc],
            "lo": bounds[0],
            "hi": bounds[1],
            "n": len(y),
            "schools": schools,
            "events": y.sum(),
            "reps": n_reps,
            "seed": 631213,
        }
    )
    store(rank, "rq1_ranking.csv")
    precision, recall, _ = precision_recall_curve(y, scores)
    store(pd.DataFrame({"recall": recall, "precision": precision}), "rq1_precision_recall.csv")


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    contract_and_pair_samples()
    prediction_diagnostics()
