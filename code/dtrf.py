"""Dual-Threshold Risk Forest. A fixed architecture for both arms, with a factorial ablation API."""

from dataclasses import dataclass
from sklearn.ensemble import RandomForestRegressor
from margins import *
from forests import forest_parameters


@dataclass(frozen=True)
class Setting:
    C: float = 0.01
    band: float = 5.0
    leaf: int = 30
    blend: float = 0.25
    seed: int = SEED


CONFIG = Setting()


def fit_logit(x, z, target, delta, pooled, config=CONFIG):
    """Threshold slopes are estimated on the training subset. Recenter at the intended event rate."""
    fit = LogisticRegression(C=config.C, solver="lbfgs", max_iter=1500, tol=1e-8)
    fit.fit(x, target.astype(int))
    if not pooled:
        return fit.predict_proba(x)[:, 1], fit.predict_proba(z)[:, 1]
    beta = [fit.coef_[0].copy()]
    for cut in (-config.band, config.band):
        fit.fit(x, (delta >= cut).astype(int))
        beta.append(fit.coef_[0].copy())
    b = np.array(beta).mean(axis=0)
    score = x @ b
    c = brentq(lambda v: expit(score + v).mean() - target.mean(), -80, 80)
    return expit(score + c), expit(z @ b + c)


def expert(train, X, Z, coupled=True, pooled=True, threshold=98, config=CONFIG, alternatives=False):
    y, a, b = events(train, threshold)
    f, s, m = margins(train, threshold)
    x = X.to_numpy()
    z = Z.to_numpy()
    if not coupled:
        _, p = fit_logit(x, z, y, m, pooled, config)
        return {"p_expert": p}
    u, pa = fit_logit(x, z, a, f, pooled, config)
    v, pb = fit_logit(x, z, b, s, pooled, config)
    omega = np.exp(brentq(lambda t: joint(u, v, np.exp(t)).mean() - y.mean(), -12, 12))
    check = joint(u, v, omega)
    assert abs(check.mean() - y.mean()) < 1e-7
    result = {"p_expert": joint(pa, pb, omega), "p_F": pa, "p_S": pb, "odds_ratio": omega}
    if alternatives:
        # Two plausible replacements: train-rate matched logit of the independent product,
        # and symmetrized chain rule, both estimated with the same slope-pooling mechanism.
        def logit(t):
            return np.log(t / (1.0 - t))

        alpha = brentq(lambda t: expit(logit(u * v) + t).mean() - y.mean(), -50, 50)
        _, s_a = fit_logit(x[a], z, b[a], s[a], pooled, config)
        _, f_b = fit_logit(x[b], z, a[b], f[b], pooled, config)
        result["rate_product"] = expit(logit(pa * pb) + alpha)
        result["symmetric_chain"] = (pa * s_a + pb * f_b) / 2
    return result


def branch(train, X, Z, guided=True, threshold=98, config=CONFIG):
    y = events(train, threshold)[0].astype(float)
    target = y
    if guided:
        margin = margins(train, threshold)[2]
        soft = np.clip(0.5 + margin / 10, 0, 1)
        target = np.column_stack([y, soft])
    m = RandomForestRegressor(n_jobs=1, random_state=config.seed, **forest_parameters(config.leaf))
    m.fit(X, target)
    predictions = m.predict(Z)
    p = predictions[:, 0] if guided else predictions
    return p


def run(train, predictors, mode="split", threshold=98, config=CONFIG, return_all=False):
    """predictors need no future information, only the columns allowed by design.expansion."""
    x, z = normalize(expansion(train, mode), expansion(predictors, mode))
    options = (0, 1) if return_all else (1,)
    heads = {
        (c, d): expert(train, x, z, bool(c), bool(d), threshold, config, return_all and c * d == 1)
        for c in options
        for d in options
    }
    core = heads[(1, 1)]
    trees = {}
    for a in options:
        u, v = normalize(inputs(train, mode, a), inputs(predictors, mode, a)) if a else (x, z)
        for b in options:
            trees[a, b] = branch(train, u, v, bool(b), threshold, config)

    def blend(tree, other):
        return (1 - config.blend) * tree + config.blend * other

    output = dict(p=blend(trees[1, 1], core["p_expert"]), p_tree=trees[1, 1], **core)
    assert np.min(output["p"]) >= 0 and np.max(output["p"]) <= 1
    if return_all:
        for (a, b), fp in trees.items():
            for (c, d), terms in heads.items():
                output[f"M{a}{b}{c}{d}"] = blend(fp, terms["p_expert"])
        output["tree_only"] = output["p_tree"]
        output["expert_only"] = output["p_expert"]
        for alt in ["rate_product", "symmetric_chain"]:
            output["alt_" + alt] = blend(trees[1, 1], core[alt])
    return pd.DataFrame(output)
