"""School-disjoint fivefold development predictions for all six classical families."""

import argparse, json
from joblib import Parallel, delayed, parallel_config
from design import *
from classical import configs, estimator


def trial(family, run, params, data, y):
    key = family + "_" + str(run).zfill(2)
    scores = []
    out = np.full(len(y), np.nan)
    for j, (tr, te, X, Z) in enumerate(data):
        m = estimator(family, params).fit(X, y[tr])
        p = m.predict_proba(Z)[:, 1]
        out[te] = p
        scores.append(loss(y[te], p))
    assert np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all()
    row = dict(
        family=family,
        model=key,
        n=len(y),
        events=int(y.sum()),
        Brier=loss(y, out),
        mean_p=out.mean(),
        params=json.dumps(params, ensure_ascii=False, sort_keys=True),
    )
    row.update({"fold_" + str(i + 1): s for i, s in enumerate(scores)})
    print(key, row["Brier"], flush=True)
    return row, out


def main(jobs):
    d = load_dev()
    info = dev_keys(d)
    data = dev_arrays(d)
    y = d.Y.to_numpy(dtype=int)
    pd.testing.assert_frame_equal(info, pd.read_csv(OUT / "development_folds.csv"), check_dtype=False)
    print(
        "n,schools,events,predictors,sha256",
        len(d),
        d.UNITID.nunique(),
        y.sum(),
        data[0][2].shape[1],
        cfg_hash(d),
        flush=True,
    )
    with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
        tasks = [
            delayed(trial)(family, r, params, data, y)
            for family, grid in configs().items()
            for r, params in enumerate(grid, 1)
        ]
        result = Parallel()(tasks)
    table = pd.DataFrame([row for row, p in result])
    for row, p in result:
        info[row["model"]] = p
    table["rank"] = table.groupby("family").Brier.rank(method="first")
    table["keys_sha256"] = cfg_hash(d)
    save_csv(table, "classics_grid.csv", RES)
    best = table.loc[table["rank"] == 1].sort_values("Brier")
    assert len(best) == 6
    save_csv(best, "classics_best.csv", RES)
    info.to_parquet(RES / "classics_oof.parquet", index=False)
    print(best[["model", "Brier", "params"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    main(p.parse_args().jobs)
