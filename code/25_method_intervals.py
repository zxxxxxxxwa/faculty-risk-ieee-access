"""Uncertainty of precision differences, conditional on the saved model predictions.
This is not a new selection rule. Resample the same schools for every comparator in a cohort.
Development bands cannot correct for reuse of data for fitting and choosing the models.
"""

from inference import groups, SEED, NBOOT
from ipeds import pd, np, RES, save_csv


def panels():
    valid = pd.read_csv(RES / "validation.csv")
    v = pd.read_parquet(RES / "validation_predictions.parquet")
    order = valid.loc[valid.model.ne("DTRF"), "model"].tolist()
    kinds = valid.set_index("model").type.to_dict()
    yield "development", v, "p", [(name, name, kinds[name]) for name in order]
    z = pd.read_parquet(RES / "test_panel.parquet")
    names = [name for name in order if kinds[name] == "classic"]
    yield (
        "oot",
        z[z.scorable],
        "p_split",
        [(name, "p_" + name.split("_")[0] + "_split", "classic") for name in names],
    )


def calculate(label, d, full, models):
    g, n = groups(d.UNITID)
    y = d.Y.to_numpy(dtype=float)
    allcols = [full] + [k for name, k, kind in models]
    loss = (d[allcols].to_numpy(dtype=float) - y[:, None]) ** 2
    sums = np.stack([np.bincount(g, weights=x) for x in loss.T], axis=1)
    b = loss.mean(axis=0)
    s = len(n)
    rng = np.random.default_rng(SEED)
    whole = []
    for offset in range(0, NBOOT, 256):
        take = rng.integers(s, size=(min(256, NBOOT - offset), s))
        count = np.stack([np.bincount(r, minlength=s) for r in take])
        whole.append((count @ sums) / (count @ n)[:, None])
    rebuilt = np.vstack(whole)
    a = rebuilt[:, 1:] - rebuilt[:, 0:1]
    ratios = a / rebuilt[:, 1:]
    assert np.isfinite(ratios).all() and len(ratios) == NBOOT
    for i, (name, col, kind) in enumerate(models):
        rec = {
            "period": label,
            "comparison": kind,
            "comparator": name,
            "n": len(y),
            "schools": s,
            "events": int(y.sum()),
            "Brier_comparator": b[i + 1],
            "Brier_full": b[0],
            "D": b[i + 1] - b[0],
            "R": 1 - b[0] / b[i + 1],
            "reps": NBOOT,
            "seed": SEED,
        }
        for tag, dist in [("D", a[:, i]), ("R", ratios[:, i])]:
            rec[tag + "_lo95"], rec[tag + "_hi95"] = np.quantile(dist, [0.025, 0.975])
            if label == "oot":
                assert len(models) == 6
                q = 0.025 / len(models)
                rec[tag + "_bonf_lo"], rec[tag + "_bonf_hi"] = np.quantile(dist, [q, 1 - q])
        unit = d.fold if label == "development" else d.year
        rec["strata_better"] = int(
            pd.Series(loss[:, i + 1] - loss[:, 0]).groupby(unit.to_numpy()).mean().gt(0).sum()
        )
        rec["strata"] = unit.nunique()
        yield rec


def main():
    out = pd.DataFrame([row for args in panels() for row in calculate(*args)])
    assert len(out) == 31 and (out.D > 0).all()
    save_csv(out, "method_intervals.csv", RES)
    print(
        out.query('period=="oot"')[
            ["comparator", "R", "R_lo95", "R_hi95", "R_bonf_lo", "R_bonf_hi", "strata_better"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
