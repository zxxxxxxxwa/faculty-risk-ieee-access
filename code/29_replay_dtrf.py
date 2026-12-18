"""Replay the complete validation and rolling DTRF predictions without importing project models.

Use the separately reconstructed design matrix from 28, training-only quantiles, Newton's method
for each of six ridge logistic fits, bisection for the margins and the joint probability, and
500 individual decision trees. Read the actual binary event counts in the bootstrap leaves.
No sklearn forest or logistic regression object and no test label enter the probability check.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor

from paths import ROOT, OUT, RES

KEY = ["UNITID", "year"]
MODES = {
    "none": [],
    "split": ["share_annual", "share_short"],
    "annual": ["share_annual"],
    "short": ["share_short"],
    "merged": ["share_year_or_less"],
}
N_TREES = 500
TOL_TREE = 1e-12
TOL_LOGIT = 1e-5


def sample_design():
    x = pd.read_parquet(OUT / "model_inputs.parquet").set_index(KEY, verify_integrity=True)
    meta = pd.read_csv(OUT / "predictor_dictionary.csv")
    assert x.columns.tolist() == meta.feature.tolist()
    assert x.index.is_monotonic_increasing
    return x, meta


def tasks():
    # The published forecasts contain identifiers, probabilities, and summaries of training data.
    base = pd.read_parquet(OUT / "baseline.parquet", columns=KEY + ["F"]).set_index(
        KEY, verify_integrity=True
    )
    train_fields = KEY + ["F", "S", "F_h2", "F_h3", "S_h2", "S_h3"]
    # This upper bound is the last training baseline of the last exercise.
    hist = pd.read_parquet(
        OUT / "cohort.parquet",
        columns=train_fields,
        filters=[("year", "<=", 2018), ("scorable", "==", True)],
    ).set_index(KEY, verify_integrity=True)
    folds = pd.read_csv(OUT / "development_folds.csv", usecols=KEY + ["fold"]).set_index(
        KEY, verify_integrity=True
    )
    columns = ["p", "p_F", "p_S", "p_expert", "p_tree", "odds_ratio"]
    dev = pd.read_parquet(RES / "validation_predictions.parquet", columns=KEY + columns).set_index(KEY)
    assert folds.index.equals(dev.index)
    for j in range(1, 6):
        train = hist.loc[folds.index[folds.fold != j]]
        ref = dev.loc[folds.index[folds.fold == j]]
        assert not set(train.index.get_level_values(0)) & set(ref.index.get_level_values(0))
        assert train.index.get_level_values(1).max() == 2015
        yield "development", j, "split", 98, train, ref
    for scenario, thr, floor in [("main", 98, 50), ("enrollment100", 100, 50), ("faculty100", 98, 100)]:
        issued = pd.read_parquet(RES / ("issued_" + scenario + ".parquet")).set_index(
            KEY, verify_integrity=True
        )
        assert not set(["Y", "F_h2", "F_h3", "S_h2", "S_h3", "scorable"]) & set(issued.columns)
        for b in range(2018, 2022):
            train = hist[(hist.index.get_level_values("year") <= b - 3) & (hist.F >= floor)].sort_index()
            pop = base[(base.index.get_level_values("year") == b) & (base.F >= floor)].sort_index().index
            assert train.index.get_level_values(1).max() == b - 3
            for mode in MODES if scenario == "main" else ["none", "split"]:
                ref = issued[issued.index.get_level_values("year") == b][
                    [k + "_" + mode for k in columns]
                ]
                assert ref.index.equals(pop)
                ref.columns = columns
                yield scenario, b, mode, thr, train, ref


def transform(x, meta, mode, train_idx, test_idx):
    common = meta.loc[meta.group.eq("shared"), "feature"].tolist()
    extra = meta.loc[meta.group.eq("tree_A"), "feature"].tolist()
    names = common + MODES[mode] + extra
    nlogit = len(names) - len(extra)
    trims = meta.set_index("feature").loc[names, "trim"].to_numpy(bool)
    features = x.loc[:, names]
    tr = features.loc[train_idx].to_numpy(float)
    te = features.loc[test_idx].to_numpy(float)
    limits = np.quantile(tr, [0.005, 0.995], axis=0, method="linear")
    lo = np.where(trims, limits[0], -np.inf)
    hi = np.where(trims, limits[1], np.inf)
    u = np.minimum(np.maximum(tr, lo), hi)
    v = np.minimum(np.maximum(te, lo), hi)
    center = u.mean(axis=0)
    scale = u.std(axis=0, ddof=0)
    scale[scale == 0] = 1.0
    pars = pd.DataFrame(
        dict(
            position=np.arange(1, len(names) + 1),
            feature=names,
            in_logit=np.arange(len(names)) < nlogit,
            low=np.where(trims, lo, np.nan),
            high=np.where(trims, hi, np.nan),
            center=center,
            scale=scale,
        )
    )
    return (u - center) / scale, (v - center) / scale, nlogit, pars


def targets(training, tau):
    # Raw counts in the historical sample. Use no stored joint labels.
    F = training.F.to_numpy(float)
    S = training.S.to_numpy(float)
    fmax = training[["F_h2", "F_h3"]].to_numpy(float).max(axis=1)
    smin = training[["S_h2", "S_h3"]].to_numpy(float).min(axis=1)
    f = (95 * F - 100 * fmax) / F
    s = (100 * smin - tau * S) / S
    y = ((20 * fmax <= 19 * F) & (100 * smin >= tau * S)).astype(float)
    assert np.array_equal(y, (np.minimum(f, s) >= 0).astype(float))
    aux = np.clip(0.5 + np.minimum(f, s) / 10.0, 0.0, 1.0)
    return f, s, np.column_stack((y, aux))


def ridge(x, y):
    # Minimize sum of Bernoulli negative log likelihoods + ||b||^2/(2*C), C = .01.
    a = np.column_stack([np.ones(len(x)), x])
    coeff = np.zeros(a.shape[1])
    coeff[0] = np.log(y.sum() / (len(y) - y.sum()))
    reg = np.diag(np.r_[0.0, np.repeat(100.0, x.shape[1])])
    for i in range(60):
        p = expit(a @ coeff)
        grad = a.T @ (p - y) + reg @ coeff
        if max(abs(grad)) < 1.0e-9:
            return coeff[1:]
        curvature = (a.T * (p * (1 - p))) @ a + reg
        shift = np.linalg.solve(curvature, grad)
        coeff -= shift
    raise ArithmeticError("Newton sequence did not converge")


def match_rate(rate_fn, rate, low, high):
    assert rate_fn(low) < rate < rate_fn(high)
    for _ in range(60):
        mid = (high + low) * 0.5
        if rate_fn(mid) < rate:
            low = mid
        else:
            high = mid
    return (high + low) * 0.5


def margin_fit(x, z, delta):
    slope = sum(ridge(x, (delta >= k).astype(float)) for k in [-5, 0, 5]) / 3.0
    s = x @ slope
    intercept = match_rate(lambda a: expit(s + a).mean(), (delta >= 0).mean(), -70.0, 70.0)
    return expit(s + intercept), expit(z @ slope + intercept)


def intersection(u, v, theta):
    # Monotone bisection directly on the four cell cross products in the feasible interval.
    low = np.maximum(0.0, u + v - 1.0)
    high = np.minimum(u, v)
    for _ in range(50):
        mid = (low + high) * 0.5
        left = mid * (1.0 - u - v + mid)
        right = theta * (u - mid) * (v - mid)
        below = left < right
        low = np.where(below, mid, low)
        high = np.where(below, high, mid)
    return (low + high) * 0.5


def joint_prob(x, z, f, s, rate):
    a, fr = margin_fit(x, z, f)
    b, sr = margin_fit(x, z, s)
    logodds = match_rate(lambda t: intersection(a, b, np.exp(t)).mean(), rate, -10.0, 10.0)
    theta = np.exp(logodds)
    return fr, sr, intersection(fr, sr, theta), theta


def leaf_means(x, z, response):
    # The forest uses one bootstrap of training rows for each seed. Reconstruct in-bag
    # frequencies and compute each leaf proportion from Y rather than calling predict().
    a = np.ascontiguousarray(x, dtype=np.float32)
    b = np.ascontiguousarray(z, dtype=np.float32)
    y = response[:, 0]
    n = len(y)
    trial = np.random.RandomState(631213)
    seeds = trial.randint(0, 2147483647, size=N_TREES)
    total = np.zeros(len(b))
    for seed in seeds:
        draws = np.random.RandomState(seed).randint(n, size=n, dtype=np.int32)
        weights = np.bincount(draws, minlength=n).astype(float)
        tree = DecisionTreeRegressor(
            max_features=math.isqrt(x.shape[1]),
            min_samples_leaf=30,
            random_state=int(seed),
            criterion="squared_error",
        )
        tree.fit(a, response, sample_weight=weights)
        leaves = tree.apply(a)
        idx = tree.apply(b)
        numerator = np.bincount(leaves[draws], weights=y[draws])
        denom = np.bincount(leaves[draws])
        assert np.all(denom[idx] > 0)
        total += numerator[idx] / denom[idx]
    return total / len(seeds)


def recompute(frame, meta, task):
    name, period, mode, tau, train, ref = task
    x, z, width, stats = transform(frame, meta, mode, train.index, ref.index)
    f, s, target = targets(train, tau)
    a, b, q, theta = joint_prob(x[:, :width], z[:, :width], f, s, target[:, 0].mean())
    p_tree = leaf_means(x, z, target)
    estimates = {
        "p": (3 * p_tree + q) / 4.0,
        "p_F": a,
        "p_S": b,
        "p_expert": q,
        "p_tree": p_tree,
        "odds_ratio": theta,
    }
    delta = {k: np.max(np.abs(value - ref[k].to_numpy())) for k, value in estimates.items()}
    index = dict(scenario=name, period=period, arm=mode)
    audit = dict(
        **index,
        tau=tau,
        n_train=len(train),
        n=len(ref),
        true_train=int(target[:, 0].sum()),
        features=x.shape[1],
        logit_inputs=width,
        trees=N_TREES,
        **{"maxerr_" + k: v for k, v in delta.items()},
    )
    print(
        name,
        period,
        mode,
        "n",
        len(ref),
        "err_tree",
        delta["p_tree"],
        "err_q",
        delta["p_expert"],
        "err_p",
        delta["p"],
        flush=True,
    )
    assert delta["p_tree"] < TOL_TREE, audit
    assert all(v < TOL_LOGIT for k, v in delta.items() if k != "odds_ratio"), audit
    assert delta["odds_ratio"] < TOL_LOGIT, audit
    values = pd.DataFrame(estimates, index=ref.index).reset_index().assign(**index)
    return audit, stats.assign(**index), values


def main():
    x, meta = sample_design()
    records = [recompute(x, meta, t) for t in tasks()]
    assert len(records) == 41
    audit = pd.DataFrame([a for a, _, _ in records])
    stats = pd.concat([b for _, b, _ in records], ignore_index=True)
    reps = pd.concat([v for _, _, v in records], ignore_index=True)
    assert len(reps) == audit.n.sum()
    assert not reps.duplicated(KEY + ["scenario", "period", "arm"]).any()
    audit.to_csv(
        RES / "independent_model_check.csv", index=False, float_format="%.17g", lineterminator="\n"
    )
    stats.to_csv(RES / "fitted_transforms.csv", index=False, float_format="%.17g", lineterminator="\n")
    reps.to_parquet(RES / "independent_probabilities.parquet", index=False)
    print(len(audit), "fits", len(reps), "predictions", audit.filter(regex="^maxerr").max().to_dict())


if __name__ == "__main__":
    main()
