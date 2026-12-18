"""Development mechanisms for the two-threshold joint risk.
Each target is derived only on historical training cases. No future columns in input transforms.
"""

from design import *
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.optimize import brentq


def imbalance(d):
    """Pre-baseline changes and staff adjustment capacity; no use of contract length."""
    p = d[BASE_INPUTS + [k + "_lag" for k in BASE_INPUTS]].astype(float)
    f = np.log(p.F / p.F_lag)
    s = np.log(p.S / p.S_lag)
    i = np.arcsinh(p.instruction / 1000) - np.arcsinh(p.instruction_lag / 1000)
    z = pd.DataFrame(index=p.index)
    z["growth_F_S_gap"] = f - s
    z["growth_F_I_gap"] = f - i
    z["growth_F_abs"] = np.abs(f)
    z["growth_S_abs"] = np.abs(s)
    z["growth_total_churn"] = (
        np.abs(p.N - p.N_lag) + np.abs(p["T"] - p.T_lag) + np.abs(p.K - p.K_lag)
    ) / p.F
    z["growth_N_scaled"] = (p.N - p.N_lag) / np.ceil(p.F / 20)
    z["growth_TK_scaled"] = (p["T"] + p.K - p.T_lag - p.K_lag) / np.ceil(p.F / 20)
    z["growth_F_overhang"] = np.minimum(f, -s)  # weaker of the two recent reversals
    z["growth_volatility"] = np.maximum(np.abs(f), np.abs(s))
    return z.reset_index(drop=True)


def inputs(d, mode, add_gaps):
    raw = expansion(d, mode)
    return pd.concat([raw, imbalance(d)], axis=1) if add_gaps else raw


def events(d, threshold=98):
    a = (d.Fmax * 100 <= d.F * 95).to_numpy(dtype=bool)
    b = (d.Smin * 100 >= d.S * threshold).to_numpy(dtype=bool)
    y = a & b
    expected = d["Y" if threshold == 98 else "Y_strict"].to_numpy(dtype=bool)
    assert np.array_equal(y, expected)
    return y, a, b


def margins(d, threshold=98):
    f = ((95 * d.F - 100 * d.Fmax) / d.F).to_numpy(dtype=float)
    s = ((100 * d.Smin - threshold * d.S) / d.S).to_numpy(dtype=float)
    return f, s, np.minimum(f, s)


def joint(a, b, odds):
    """Fréchet-feasible root of constant cross-product-ratio coupling."""
    if abs(odds - 1) < 1e-10:
        return a * b
    q = 1 + (odds - 1) * (a + b)
    disc = np.maximum(q * q - 4 * odds * (odds - 1) * a * b, 0)
    out = 2 * odds * a * b / (q + np.sqrt(disc))
    assert (out >= np.maximum(a + b - 1, 0) - 1e-9).all() and (out <= np.minimum(a, b) + 1e-9).all()
    return out
