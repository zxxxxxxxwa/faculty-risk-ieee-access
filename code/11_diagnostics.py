"""Diagnostics for performance, joint outcomes, school-level attributions and reporting artifacts."""

from ipeds import *
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import logit
from scipy.stats import spearmanr
import statsmodels.api as sm


def periods(frame):
    yield "pool", frame
    for y, g in frame.groupby("year"):
        yield str(y), g


def calibration(d):
    methods = {
        "DTRF_no": "p_none",
        "DTRF": "p_split",
        "EBM_no": "p_EBM_none",
        "EBM": "p_EBM_split",
        "RF": "p_RF_split",
        "KNN": "p_KNN_split",
        "CART": "p_CART_split",
        "Logit": "p_Logit_split",
        "GBDT": "p_GBDT_split",
        "training_rate": "train_prevalence",
    }
    metrics = []
    bins = []
    for per, g in periods(d[d.scorable]):
        y = g.Y.to_numpy(dtype=float)
        for method, col in methods.items():
            p = g[col].to_numpy()
            assert np.isfinite(p).all()
            slope = intercept = np.nan
            if p.std() > 1e-9 and method != "training_rate":
                predlog = logit(np.clip(p, 1e-8, 1 - 1e-8))
                fit = sm.GLM(y, sm.add_constant(predlog), family=sm.families.Binomial()).fit()
                intercept, slope = fit.params
            brier = ((p - y) ** 2).mean()
            prior = ((g.train_prevalence.to_numpy() - y) ** 2).mean()
            metrics.append(
                dict(
                    period=per,
                    method=method,
                    n=len(y),
                    cases=y.sum(),
                    Brier=brier,
                    BSS_vs_train_prior=1 - brier / prior,
                    mean_p=p.mean(),
                    observed=y.mean(),
                    bias=p.mean() - y.mean(),
                    intercept=intercept,
                    slope=slope,
                    auc=roc_auc_score(y, p),
                    AP=average_precision_score(y, p),
                )
            )
            if method not in ["DTRF", "EBM", "DTRF_no", "EBM_no"]:
                continue
            # Each bin has similar size within one model; boundaries may differ.
            for i, k in enumerate(np.array_split(np.argsort(p, kind="stable"), 10)):
                bins.append(
                    dict(
                        period=per,
                        method=method,
                        decile=i + 1,
                        n=len(k),
                        mean_p=p[k].mean(),
                        min_p=p[k].min(),
                        max_p=p[k].max(),
                        observed=y[k].mean(),
                        events=int(y[k].sum()),
                    )
                )
    save_csv(pd.DataFrame(metrics), "oot_performance.csv", RES)
    save_csv(pd.DataFrame(bins), "calibration_deciles.csv", RES)


if __name__ == "__main__":
    calibration(pd.read_parquet(RES / "test_panel.parquet"))
