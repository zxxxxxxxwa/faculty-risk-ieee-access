"""Independent recheck of paired estimates, score tests, Holm adjustments and stored bootstrap draws."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss

from paths import RES as R


def holm(z):
    a = np.asarray(z)
    order = np.argsort(z)
    val = np.maximum.accumulate(a[order] * np.arange(len(a), 0, -1)).clip(max=1)
    return val[np.argsort(order)]


def fit(z, ids):
    model = sm.OLS(np.asarray(z), np.ones(len(z))).fit(
        cov_type="cluster", cov_kwds={"groups": np.asarray(ids), "use_correction": True}, use_t=True
    )
    return model.params[0], model.bse[0], model.tvalues[0], model.pvalues[0]


def resample(z, keys):
    # Alternate bootstrap implementation: turns a sample of schools into multiplicity weights.
    table = z.groupby("UNITID", sort=True)[["loss0", "diff", "rows"]].sum().to_numpy()
    rng = np.random.default_rng(631213)
    n = len(table)
    for start in range(0, max(keys) + 1):
        idx = rng.integers(n, size=n)
        if start in keys:
            c = np.bincount(idx, minlength=n)
            den, diff, N = c @ table
            yield start, np.array([diff / N, diff / den])


def main():
    s = pd.read_parquet(R / "paired_predictions.parquet")
    stored = pd.read_csv(R / "inference.csv", float_precision="round_trip")
    rows = []
    draws = np.load(R / "school_bootstrap.npz")
    for r in stored.itertuples():
        z = s[(s.scenario == r.scenario) & s.scorable].copy()
        b0 = brier_score_loss(z.y, z.p0)
        b1 = brier_score_loss(z.y, z.p1)
        z["loss0"] = (z.y - z.p0) ** 2
        z["diff"] = (z.p1 - z.p0) * (2 * z.y - z.p0 - z.p1)
        z["rows"] = 1
        d, se, td, p = fit(z["diff"], z.UNITID)

        def tost(margin):
            l = fit(z["diff"] + margin * z.loss0, z.UNITID)[2]
            u = fit(z["diff"] - margin * z.loss0, z.UNITID)[2]
            return max(t.sf(l, z.UNITID.nunique() - 1), t.cdf(u, z.UNITID.nunique() - 1))

        score = tost(0.01)
        strict = tost(0.005)
        np.testing.assert_allclose(
            [b0, b1, d, d / b0, se, td, p, score, strict],
            [r.B0, r.B1, r.D, r.R, r.se_D, r.t_difference, r.p_difference, r.p_equiv_1, r.p_equiv_05],
            rtol=1e-10,
            atol=1e-30,
        )
        assert len(z) == r.n and z.UNITID.nunique() == r.schools and z.y.sum() == r.events
        boot = draws[r.scenario]
        assert boot.shape == (20000, 2)
        spot = {0, 7, 255, 256, 997, 8000, 19999}
        check = 0.0
        for j, b in resample(z, spot):
            check = max(check, np.max(np.abs(b - boot[j, :])))
        assert check < 1e-12
        # Calculate the endpoints using explicit order-statistic interpolation.
        ordered = np.sort(boot, axis=0)
        for tail, q in [("lo", 0.025), ("hi", 0.975)]:
            u = q * (len(boot) - 1)
            k = int(u)
            interval = ordered[k] + (u - k) * (ordered[k + 1] - ordered[k])
            np.testing.assert_allclose(
                interval,
                [getattr(r, "boot_D_" + tail + "95"), getattr(r, "boot_R_" + tail + "95")],
                atol=1e-14,
            )
        rows.append(
            dict(
                scenario=r.scenario,
                B0=b0,
                B1=b1,
                D=d,
                se_D=se,
                p_difference=p,
                p_equiv_1=score,
                p_equiv_05=strict,
                bootstrap_spots=len(spot),
                max_abs_error=check,
            )
        )
    tab = pd.DataFrame(rows)
    both = tab[["p_difference", "p_equiv_1"]].to_numpy()
    out = np.vstack([holm(both[0]), np.column_stack([holm(both[1:, j]) for j in [0, 1]])])
    np.testing.assert_allclose(
        out, stored[["holm_difference", "holm_equiv"]].to_numpy(), rtol=1e-10, atol=1e-30
    )
    np.testing.assert_allclose(
        holm(both.ravel()).reshape(4, 2),
        stored[["holm8_difference", "holm8_equiv"]],
        rtol=1e-10,
        atol=1e-30,
    )
    tab["holm_difference"] = out[:, 0]
    tab["holm_equiv"] = out[:, 1]
    tab.to_csv(R / "independent_inference_check.csv", index=False)
    print("statsmodels clustered regression and sklearn Brier check complete")
    print(
        tab[["scenario", "D", "se_D", "holm_difference", "holm_equiv", "max_abs_error"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
