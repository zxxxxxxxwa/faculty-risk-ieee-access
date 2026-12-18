"""Make predictions for all eligible schools at each issue date. No future joins in the prediction stage."""

import argparse, json, dataclasses, os
from joblib import Parallel, delayed, parallel_config
from dtrf import *
from classical import estimator, configs

SCENARIOS = {
    "main": (50, 98, "split"),
    "merged": (50, 98, "merged"),
    "enrollment100": (50, 100, "split"),
    "faculty100": (100, 98, "split"),
}
MAIN_PRED = ["none", "split", "merged", "annual", "short"]


def verify_choice():
    table = pd.read_csv(RES / "validation.csv")
    assert (
        len(table[table.type == "classic"]) == 6
        and len(table[table.type.isin(["ablation", "replacement"])]) == 19
    )
    assert table.loc[table.type != "complete", "gain"].gt(0).all()
    from paths import ARCHIVE

    schedule = OUT / "rolling_dates.csv"
    if not schedule.exists():
        schedule = ROOT / "data/rolling_dates.csv"
    assert len(pd.read_csv(schedule)) == 4
    best = pd.read_csv(RES / "classics_best.csv")
    for row in best.itertuples():
        assert configs()[row.family][int(row.model.split("_")[1]) - 1] == json.loads(row.params)
    return best


def read_asof(b, size=50):
    # Only features in the predictor contract are visible in the school list.
    features = (
        KEY + BASE_INPUTS + [c + "_lag" for c in BASE_INPUTS] + ATTR + EXTRA["split"] + EXTRA["merged"]
    )
    training = (
        pd.read_parquet(
            OUT / "cohort.parquet",
            filters=[("year", "<=", b - 3), ("scorable", "==", True), ("F", ">=", size)],
            columns=features + ["Fmax", "Smin", "Y", "Y_strict"],
        )
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    current = (
        pd.read_parquet(
            OUT / "baseline.parquet", filters=[("year", "==", b), ("F", ">=", size)], columns=features
        )
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    assert training.year.max() + 3 == b and current.year.min() == current.year.max() == b
    assert not current.duplicated(KEY).any() and not training.duplicated(KEY).any()
    assert not set(["Fmax", "Smin", "Y", "Y_strict"]) & set(current)
    return training, current


def run_dtrf(b, scenario):
    size, thr, enhanced = SCENARIOS[scenario]
    assert scenario != "merged"  # same training set as main, included there
    train, current = read_asof(b, size)
    result = current[KEY].copy()
    meta = []
    for mode in MAIN_PRED if scenario == "main" else ["none", enhanced]:
        output = run(train, current, mode, threshold=thr)
        result = pd.concat([result, output.add_suffix("_" + mode)], axis=1)
        meta.append(
            dict(
                b=b,
                scenario=scenario,
                arm=mode,
                threshold=thr,
                min_faculty=size,
                first_train=train.year.min(),
                last_train=train.year.max(),
                last_outcome=train.year.max() + 3,
                n_train=len(train),
                train_schools=train.UNITID.nunique(),
                n_forecast=len(current),
                train_events=int(events(train, thr)[0].sum()),
                train_keys=cfg_hash(train),
                issue_keys=cfg_hash(current),
                theta=output.odds_ratio.iloc[0],
                features=len(expansion(current, mode).columns),
            )
        )
    if scenario == "main":
        result["phi_annual"] = 0.5 * (
            (result.p_annual - result.p_none) + (result.p_split - result.p_short)
        )
        result["phi_short"] = 0.5 * (
            (result.p_short - result.p_none) + (result.p_split - result.p_annual)
        )
        assert np.allclose(
            result.phi_annual + result.phi_short, result.p_split - result.p_none, rtol=0, atol=1e-14
        )
    result["train_prevalence"] = events(train, thr)[0].mean()
    print("forecasted", b, scenario, len(current), flush=True)
    return result, pd.DataFrame(meta)


def run_classic(b, best):
    from scipy.special import expit

    train, current = read_asof(b)
    w = current[KEY].copy()
    y = train.Y.to_numpy(dtype=int)
    for mode in ["split", "none"]:
        x, z = normalize(expansion(train, mode), expansion(current, mode))
        for row in best.itertuples():
            if mode == "none" and row.family != "EBM":
                continue
            model = estimator(row.family, json.loads(row.params)).fit(x, y)
            p = model.predict_proba(z)[:, 1]
            w["p_" + row.family + "_" + mode] = p
            if row.family == "EBM" and mode == "split":
                terms = model.eval_terms(z)
                assert len(model.term_features_) == z.shape[1] and all(
                    len(k) == 1 for k in model.term_features_
                )
                val = {z.columns[f[0]]: terms[:, j] for j, f in enumerate(model.term_features_)}
                eta = float(np.ravel(model.intercept_)[0]) + terms.sum(axis=1)
                assert np.allclose(expit(eta), p, rtol=1e-9, atol=1e-13)
                w["logit_annual"] = val["share_annual"]
                w["logit_short"] = val["share_short"]
                w["logit_contract"] = w.logit_annual + w.logit_short
                w["ebm_local_delta"] = p - expit(eta - w.logit_contract)
    print("forecasted references", b, len(w), flush=True)
    return w


def main(jobs):
    best = verify_choice()
    years = range(2018, 2022)
    tasks = [(b, k) for k in ["main", "enrollment100", "faculty100"] for b in years]
    with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
        forecasts = Parallel()(delayed(run_dtrf)(b, k) for b, k in tasks)
    raw = pd.concat([tbl for pred, tbl in forecasts], ignore_index=True)
    save_csv(raw, "training_manifest.csv", RES)
    frames = {
        k: pd.concat([pred for (b, j), (pred, m) in zip(tasks, forecasts) if j == k], ignore_index=True)
        for k in ["main", "enrollment100", "faculty100"]
    }
    # Hold scores until all forecasts have been saved; create temporary outputs for recovery.
    for k, df in frames.items():
        df.to_parquet(RES / f"issued_{k}.parquet", index=False)
    finish(jobs, best, frames["main"])


def finish(jobs, best, pred_main):
    years = range(2018, 2022)
    with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
        other = Parallel()(delayed(run_classic)(b, best) for b in years)
    classic = pd.concat(other, ignore_index=True)
    assert pred_main[KEY].equals(classic[KEY])
    classic.to_parquet(RES / "issued_classic.parquet", index=False)
    meta = dict(
        settings=dataclasses.asdict(CONFIG),
        seed=SEED,
        scenarios=SCENARIOS,
        input_sha=sha(OUT / "baseline.parquet"),
        training_file_sha=sha(OUT / "cohort.parquet"),
        issued={f.name: sha(f) for f in sorted(RES.glob("issued_*.parquet"))},
    )
    (RES / "forecasts.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print("All issued. Outcomes not joined at issue.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    main(ap.parse_args().jobs)
