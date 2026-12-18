"""Additional development benchmark: give the exact nine branch A features to all six families.
Reuses the original candidate grid and folds. Never reads out-of-time forecasts or outcomes.
"""

import argparse, importlib
from joblib import Parallel, delayed, parallel_config
from design import *
from margins import inputs
from classical import configs

trial = importlib.import_module("04_classics").trial


def main(jobs):
    d = load_dev()
    info = dev_keys(d)
    x = inputs(d, "split", True)
    assert x.shape == (3438, 49)
    data = [(tr, te, *normalize(x.iloc[tr], x.iloc[te])) for tr, te in splits(d)]
    y = d.Y.to_numpy(dtype=int)
    with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
        runs = Parallel()(
            delayed(trial)(f, k, ps, data, y)
            for f, grid in configs().items()
            for k, ps in enumerate(grid, 1)
        )
    table = pd.DataFrame([q for q, v in runs])
    for q, v in runs:
        info[q["model"]] = v
    table["rank"] = table.groupby("family").Brier.rank(method="first")
    table["keys_sha256"] = cfg_hash(d)
    ref = pd.read_csv(RES / "classics_grid.csv")
    assert ref[["family", "model", "params", "keys_sha256"]].equals(
        table[["family", "model", "params", "keys_sha256"]]
    )
    tab = pd.read_csv(RES / "validation.csv", float_precision="round_trip")
    best = tab.loc[tab.model.eq("DTRF"), "Brier"].item()
    table["Brier_minus_DTRF"] = table.Brier - best
    table["DTRF_improvement_pct"] = 100 * (1 - best / table.Brier)
    table["features"] = x.shape[1]
    save_csv(table, "shared_features_grid.csv", RES)
    info.to_parquet(RES / "shared_features_oof.parquet", index=False)
    top = table[table["rank"] == 1].sort_values("Brier")
    assert len(top) == 6
    save_csv(top, "shared_features_best.csv", RES)
    print(top[["model", "Brier", "Brier_minus_DTRF", "DTRF_improvement_pct"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    main(ap.parse_args().jobs)
