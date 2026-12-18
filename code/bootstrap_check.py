"""Independent school-bootstrap verification from the original study audit."""

from ipeds import RES, pd, np
import json


def csv(name, dest=RES):
    return pd.read_csv(dest / (name + ".csv"), float_precision="round_trip")


def bootstrap_recheck():
    """Check every stored draw and solve each ratio interval by a quadratic equality."""
    from scipy.stats import t

    table = pd.concat(
        [csv("inference"), csv("annual_and_ebm").query("scenario=='EBM' and period=='pool'")],
        ignore_index=True,
    )
    assert len(table) == 5
    pairs = pd.read_parquet(RES / "paired_predictions.parquet")
    max_draw = 0.0
    max_root = 0.0
    checked = 0
    with np.load(RES / "school_bootstrap.npz", allow_pickle=False) as boot:
        assert set(boot.files) == set(table.scenario)
        for rec in table.itertuples():
            x = pairs[pairs.scenario.eq(rec.scenario) & pairs.scorable].copy()
            # Recompute the loss difference in factored form before aggregating.
            x["base"] = (x.y - x.p0) ** 2
            x["increment"] = (x.p1 - x.p0) * (2 * x.y - x.p0 - x.p1)
            x["units"] = 1
            cluster = (
                x.groupby("UNITID", sort=True)[["units", "base", "increment"]].sum().to_numpy(float)
            )
            n, b, d = cluster.sum(axis=0)
            G = len(cluster)
            assert n == rec.n and G == rec.schools
            means = np.array((b, d)) / n
            errors = cluster[:, 1:] - cluster[:, 0:1] * means
            covariance = (errors.T @ errors) * (G / (G - 1)) / n**2
            # (D - r B0)^2 = critical^2 * var(D - r B0).
            for level, q in [("90", 0.95), ("95", 0.975)]:
                scaled = covariance * t.ppf(q, G - 1) ** 2
                diff = np.outer(means, means) - scaled
                coefficients = [diff[0, 0], -2 * diff[0, 1], diff[1, 1]]
                roots = np.sort(np.roots(coefficients))
                assert np.isreal(roots).all() and coefficients[0] > 0
                expected = np.array(
                    [getattr(rec, "score_R_lo" + level), getattr(rec, "score_R_hi" + level)]
                )
                max_root = max(max_root, float(np.max(abs(roots - expected))))
            original = boot[rec.scenario]
            rand = np.random.default_rng(631213)
            assert original.shape == (20000, 2)
            # Use multiplicities rather than direct summation of repeated school records.
            for start in range(0, len(original), 200):
                ix = rand.integers(G, size=(200, G))
                counts = np.stack([np.bincount(row, minlength=G) for row in ix])
                counts_sum, loss, delta = (counts @ cluster).T
                new = np.column_stack((delta / counts_sum, delta / loss))
                observed = original[start : start + 200]
                max_draw = max(max_draw, float(np.max(abs(new - observed))))
                checked += len(new)
    assert checked == 100000 and max_draw < 1e-12 and max_root < 1e-11, (checked, max_draw, max_root)
    return dict(
        sets=len(table),
        draws=checked,
        score_endpoints=4 * len(table),
        max_absolute_draw_difference=max_draw,
        max_absolute_score_endpoint_difference=max_root,
    )


if __name__ == "__main__":
    result = bootstrap_recheck()
    print(result)
    (RES / "bootstrap_recheck.json").write_text(json.dumps(result, indent=2) + "\n")
