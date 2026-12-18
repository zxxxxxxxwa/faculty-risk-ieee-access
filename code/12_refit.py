"""Post-lock training sensitivity. Fixed task and hyperparameters. No model selection or new p tests.
Each completed run is recorded immediately and can be resumed. Predictions are in test-panel key order.
"""

import argparse, json, time
from dataclasses import replace
from joblib import Parallel, delayed, parallel_config
from dtrf import *

CACHE = RES / "refit"
N_PANEL = 199
N_SEEDS = 10


def fingerprint():
    return hashlib.sha256(
        "".join(
            sha(path)
            for path in [
                Path(__file__),
                ROOT / "code" / "dtrf.py",
                ROOT / "code" / "design.py",
                ROOT / "code" / "margins.py",
                ROOT / "code" / "forests.py",
                OUT / "cohort.parquet",
                RES / "issued_main.parquet",
            ]
        ).encode()
    ).hexdigest()


def replicate(r, runid):
    path = CACHE / f"{r:03d}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            assert str(f["runid"]) == runid
            return json.loads(str(f["summary"]))
    tic = time.monotonic()
    df = pd.read_parquet(OUT / "cohort.parquet").sort_values(KEY).reset_index(drop=True)
    idx = np.sort(df.UNITID.unique())
    rng = np.random.default_rng(812000 + r)
    if r <= N_SEEDS:
        typ = "seed"
        seed = int(rng.integers(1, 2**31 - 1))
        weights = np.ones(len(idx), int)
    else:
        typ = "panel"
        seed = SEED
        weights = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    df["w"] = weights[np.searchsorted(idx, df.UNITID)]
    forecasts = []
    basevars = KEY + BASE_INPUTS + [c + "_lag" for c in BASE_INPUTS] + ATTR + EXTRA["split"]
    for b in range(2018, 2022):
        train = df[df.scorable & df.year.le(b - 3)]
        train = train.loc[train.index.repeat(train.w.to_numpy())].reset_index(drop=True)
        current = df.loc[df.year.eq(b), basevars].reset_index(drop=True)
        assert train.year.max() == b - 3
        period = current[KEY].copy()
        for mode in ("none", "split"):
            period[mode] = run(train, current, mode, config=replace(CONFIG, seed=seed))["p"]
        forecasts.append(period)
    issued = pd.concat(forecasts, ignore_index=True)
    saved = pd.read_parquet(RES / "issued_main.parquet", columns=KEY + ["p_none", "p_split"])
    assert issued[KEY].equals(saved[KEY])
    d = issued.merge(df[KEY + ["scorable", "Y", "w"]], how="left", on=KEY, validate="one_to_one")
    s = d[d.scorable & d.w.gt(0)].copy()
    labels = s.Y.to_numpy(dtype=float)
    score0 = np.average((s.none - labels) ** 2, weights=s.w)
    score1 = np.average((s.split - labels) ** 2, weights=s.w)
    R = 1 - score1 / score0
    out = dict(
        replicate=r,
        type=typ,
        seed=seed,
        n=int(s.w.sum()),
        distinct=int(s.UNITID.nunique()),
        events=int((s.Y * s.w).sum()),
        B0=score0,
        B1=score1,
        D=score0 - score1,
        R=R,
        pred_correlation=np.corrcoef(issued.split - issued.none, saved.p_split - saved.p_none)[0, 1],
    )
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            weights=weights,
            ids=idx,
            none=issued.none.to_numpy(),
            split=issued.split.to_numpy(),
            summary=json.dumps(out),
            runid=runid,
        )
    tmp.replace(path)
    print("done", r, typ, "elapsed", round(time.monotonic() - tic, 1), "s", flush=True)
    return out


def main(jobs):
    CACHE.mkdir(exist_ok=True)
    runid = fingerprint()
    with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
        rows = Parallel(batch_size=1)(
            delayed(replicate)(r, runid) for r in range(1, N_PANEL + N_SEEDS + 1)
        )
    data = pd.DataFrame(rows).sort_values("replicate")
    save_csv(data, "refit_replicates.csv", RES)
    summary = []
    for kind, g in data.groupby("type"):
        for v in ["D", "R", "pred_correlation"]:
            z = g[v].to_numpy()
            q = np.quantile(z, [0.025, 0.05, 0.5, 0.95, 0.975])
            summary.append(
                dict(
                    variation=kind,
                    quantity=v,
                    reps=len(z),
                    mean=z.mean(),
                    sd=z.std(ddof=1),
                    low=z.min(),
                    p025=q[0],
                    p05=q[1],
                    median=q[2],
                    p95=q[3],
                    p975=q[4],
                    high=z.max(),
                )
            )
    save_csv(pd.DataFrame(summary), "refit_summary.csv", RES)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    main(ap.parse_args().jobs)
