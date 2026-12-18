"""Design-stage matching and diagnostics. Outcome change estimators are in 11_events.py.
A matching unit is one eligible baseline. Exact year x sector blocks. Controls may be reused.
"""

from models import *
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import logsumexp

MAIN = ["ratio", "retention", "grad", "pt_share"]
ALTERNATES = {"ratio": "ratio_item", "retention": "ret_exact", "pt_share": "pt_half"}
CHECKS = ["strict", "all_controls", "growth"]
OTHER = ["bounded", "first", "same", "extra_leads"]
RIDGE = 0.0001
CALIPER = 0.25


def endpoint(y, spec):
    if spec == "alternative":
        return ALTERNATES[y]
    if spec == "quarter":
        return "pt_quarter"
    return y


def offsets(y):
    return (7, 8) if y == "grad" else (2, 3)


def data():
    d = order(read("study.parquet"))
    mix = read("mix.parquet")
    d = d.merge(mix, how="left", on=KEY, validate="1:1")
    assert d[KEY].equals(mix[KEY])
    d["block"] = d.year.astype(str) + "_" + d.SECTOR.astype(str)
    d["D2"] = np.log(d.S_2 / d.S)
    d["D3"] = np.log(d.S_3 / d.S)
    d["pre_hire"] = 100 * d.H_F / d.F
    d["S100"] = d.S / 100
    return d


def make_pool(d, y, spec):
    field = endpoint(y, spec)
    h, k = offsets(y)
    keep = d.Y.eq(1) | d.steady
    if spec == "strict":
        keep &= d.strict
    if spec == "bounded":
        keep &= d.on_target
    if spec == "same":
        keep &= d.stable_tenure & d.stable_sector & d.stable_state & d.cross3 & d.medical.eq(0)
    if spec == "first":
        first = d.loc[d.Y == 1].groupby("UNITID").year.min()
        keep &= d.UNITID.map(first).isna() | d.year.eq(d.UNITID.map(first))
    b = d.loc[keep].copy()
    if y == "grad":
        b = b[b.year.le(2017 if spec in ("entry01", "entry1") else 2016)]
    nf = int(b.Y.sum())
    nr = int(len(b) - nf)
    if y == "grad":
        b = b[b.grad_8ok]
    if y in ["hr_F", "hr_N", "hr_J"]:
        b = b.loc[b.hire3 & b.year.ge(2018) & b.pre_hire.notna()].copy()
        field = "pre_hire"
    if y in ["P", "D_N", "D_J", "D_F", "P_pt_fac", "P_pt_nonfac"]:
        b = b[b[y].notna()].copy()
        field = "pt_share"
    if field == "pre_hire":
        b = b[b.pt_share.notna() & b["pt_share_-1"].notna()].copy()
        b["prior_change"] = b.pt_share - b["pt_share_-1"]
    else:
        required = [field, field + "_-1", field + "_" + str(h), field + "_" + str(k)]
        if spec in ["extra_leads", "lead_pool"]:
            required += [field + "_-2", field + "_-3"]
        if spec.startswith("prethree"):
            required += [field + "_-2"]
        b = b.dropna(subset=required).copy()
        b["prior_change"] = b[field] - b[field + "_-1"]
    b["start"] = b[field]
    b = b.dropna(subset=["partshare"]).copy()
    b["q_share"] = b.Q10 / 10
    b["outcome"] = y
    b["spec"] = spec
    b["status"] = b.Y
    b = order(b)
    cols = [c for c in RICH if c != "private"] + ["gPT", "partshare", "q_share", "start", "prior_change"]
    x = pd.concat([b[cols].astype(float), dummies(b, ["OBEREG"])], axis=1)
    if spec.startswith("prethree"):
        x["earlier_change"] = b[field + "_-1"] - b[field + "_-2"]
    if spec in ("growth", "prethree_growth"):
        x = pd.concat([x, b[["D2", "D3"]]], axis=1)
    if spec == "extra_leads":
        # Earlier observations are reserved for independent lead diagnostics.
        assert not any(t.endswith("_-2") or t.endswith("_-3") for t in x)
    x = x.loc[:, x.nunique() > 1].copy()
    z = b.Y.eq(1)
    scale = np.sqrt((x[z].var() + x[~z].var()) * 0.5).replace(0, 1)
    X = (x - x.mean()) / scale
    assert np.isfinite(X).all(axis=None)
    return b, x, X, scale, (nf, nr)


def pscores(b, X):
    A = pd.concat([X, dummies(b, ["block"])], axis=1).to_numpy()
    cl = LogisticRegression(C=0.2, solver="lbfgs", max_iter=2000, tol=1e-10).fit(A, b.Y.to_numpy(int))
    assert cl.n_iter_[0] < 2000
    return cl.decision_function(A)


def pairs(b, X, ell, k=5, caliper=CALIPER):
    # X, ell and status are all the algorithm may see. No student outcome values after b.
    vals = X.to_numpy()
    threshold = caliper * ell.std(ddof=1)
    grp = b.block.to_numpy()
    ids = b.UNITID.to_numpy()
    t = b.Y.eq(1).to_numpy()
    rec = []
    for i in np.flatnonzero(t):
        sel = np.flatnonzero((grp == grp[i]) & ~t & (np.abs(ell - ell[i]) <= threshold))
        if not len(sel):
            continue
        dist = ((vals[sel] - vals[i]) ** 2).sum(axis=1)
        best = np.lexsort([ids[sel], dist])[:k]
        for j in best:
            c = sel[j]
            rec.append(
                (
                    i,
                    c,
                    ids[i],
                    ids[c],
                    int(b.year.iat[i]),
                    int(b.SECTOR.iat[i]),
                    np.sqrt(dist[j]),
                    abs(ell[i] - ell[c]),
                    1 / len(best),
                )
            )
    match = pd.DataFrame(
        rec,
        columns=[
            "it",
            "ic",
            "case_id",
            "control_id",
            "year",
            "SECTOR",
            "distance",
            "logit_gap",
            "edge_weight",
        ],
    )
    assert match.it.nunique() > 0 and match.case_id.ne(match.control_id).all()
    assert match.groupby("it").size().le(k).all() and not match.duplicated(["it", "ic"]).any()
    assert np.allclose(match.groupby("it").edge_weight.sum(), 1.0)
    return match


def tilted(X, t, block, weights, ridge=RIDGE):
    """Entropy tilt of the matched controls with fixed block mass. Optimization on standardized covariates."""
    X = np.asarray(X, float)
    t = np.asarray(t, bool)
    control = ~t & (weights > 0)
    ii = np.flatnonzero(control)
    z = X[ii]
    blocks, idx = np.unique(block[ii], return_inverse=True)
    targets = np.array([weights[t & (block == key)].sum() for key in blocks])
    assert np.isclose(targets.sum(), weights[t].sum()) and targets.min() > 0
    target = np.average(X[t], axis=0, weights=weights[t])
    freq = targets / targets.sum()
    prior = np.log(weights[ii])

    def trial(lam):
        eta = z @ lam + prior
        m = np.full(len(blocks), -np.inf)
        np.maximum.at(m, idx, eta)
        q = np.exp(eta - m[idx])
        totals = np.bincount(idx, weights=q)
        prob = q / totals[idx]
        dual = freq @ (np.log(totals) + m) - lam @ target + 0.5 * ridge * np.dot(lam, lam)
        gradient = (prob * freq[idx]) @ z - target + ridge * lam
        return dual, gradient, prob * targets[idx]

    o = minimize(
        lambda lam: trial(lam)[:2],
        np.zeros(z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 3000, "gtol": 1e-10, "ftol": 1e-14, "maxcor": 32},
    )
    _, der, v = trial(o.x)
    err = np.max(np.abs(der))
    assert err < 1e-5, (o.message, err)
    w = weights.copy()
    w[ii] = v
    assert np.isfinite(w).all() and (w >= 0).all()
    return w, err, int(o.nit), np.linalg.norm(o.x)


def balance(X, t, w):
    return np.average(X[t], axis=0, weights=w[t]) - np.average(X[~t], axis=0, weights=w[~t])


def ess(v):
    v = np.asarray(v)
    return v.sum() ** 2 / (v @ v)


def solve(d, y, spec, k=5, caliper=CALIPER, force=False):
    b, x, X, scale, (nf, nr) = make_pool(d, y, spec)
    t = b.Y.to_numpy(bool)
    blocks = b.block.to_numpy()
    ell = pscores(b, X)
    edges = pairs(b, X, ell, k, caliper)
    prior = np.zeros(len(b))
    prior[edges.it.unique()] = 1.0
    prior += np.bincount(edges.ic, weights=edges.edge_weight, minlength=len(b))
    if spec in ("all_controls", "lead_pool"):
        for key in np.unique(blocks):
            g = blocks == key
            total = prior[g & t].sum()
            if total:
                prior[g & ~t] = total / (g & ~t).sum()
    init = balance(X, t, prior)
    raw = balance(X, t, np.ones(len(b)))
    apply = force or spec == "all_controls" or np.abs(init).max() > 0.10
    if apply:
        w, err, nit, dual = tilted(X, t, blocks, prior)
    else:
        w, err, nit, dual = prior.copy(), 0, 0.0, 0.0
    final = balance(X, t, w)
    b["prior"] = prior
    b["w"] = w
    b["pslogit"] = ell
    valid = b.w.gt(0)
    exposed = valid & t
    other = valid & ~t
    a = b.loc[exposed]
    r = b.loc[other]
    assert np.allclose(a.groupby("block").w.sum(), r.groupby("block").w.sum())
    assert np.isclose(len(a), w[~t].sum()) and a.w.eq(1).all()
    s = b.loc[valid]
    for piece in [b, edges]:
        piece["outcome"] = y
        piece["spec"] = spec
    weights = b[
        KEY + ["SECTOR", "STABBR", "block", "status", "outcome", "spec", "pslogit", "prior", "w"]
    ].copy()
    edges["case_year"] = b.year.to_numpy()[edges.it]
    edges["control_year"] = b.year.to_numpy()[edges.ic]
    assert edges.case_year.eq(edges.control_year).all()
    before = b[t]
    after = b[~t]
    btab = pd.DataFrame(
        dict(
            outcome=y,
            spec=spec,
            variable=list(X),
            SD=scale.to_numpy(),
            before_T=x[t].mean().to_numpy(),
            before_C=x[~t].mean().to_numpy(),
            smd_before=raw,
            smd_initial=init,
            smd_final=final,
            after_T=np.average(x[t], weights=w[t], axis=0),
            after_C=np.average(x[~t], weights=w[~t], axis=0),
        )
    )
    cweights = r.groupby("UNITID").w.sum()
    az = a.groupby("UNITID").w.sum()
    report = dict(
        outcome=y,
        spec=spec,
        possible_T=nf,
        possible_C=nr,
        complete_T=len(before),
        complete_C=len(after),
        missing_T=nf - len(before),
        missing_C=nr - len(after),
        no_match=len(before) - len(a),
        n_T=len(a),
        n_C=len(r),
        n=len(s),
        schools=s.UNITID.nunique(),
        schools_T=a.UNITID.nunique(),
        schools_C=r.UNITID.nunique(),
        schools_both=len(set(a.UNITID) & set(r.UNITID)),
        first=int(a.year.min()),
        last=int(a.year.max()),
        mean_n_pairs=len(edges) / len(a),
        max_reuse=int(edges.ic.value_counts().max()),
        n_blocks=a.block.nunique(),
        caliper=caliper,
        k=k,
        tilted=apply,
        solver_error=err,
        n_iter=nit,
        norm_lambda=dual,
        max_before=abs(raw).max(),
        max_initial=abs(init).max(),
        max_final=abs(final).max(),
        max_col=list(X)[np.argmax(abs(final))],
        ess_T_sch=ess(az),
        ess_C_sch=ess(cweights),
        ess_C=ess(r.w),
        max_control_weight=r.w.max(),
        max_control_pct=100 * cweights.max() / len(a),
    )
    return report, btab, weights, edges.drop(columns=["it", "ic"])


def roster():
    for y in MAIN:
        yield y, "main"
        if y in ["pt_share", "ratio"]:
            for spec in CHECKS:
                yield y, spec
