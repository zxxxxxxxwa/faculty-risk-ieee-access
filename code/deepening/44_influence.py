"""Post-report school influence check. Delete every school with all its years. Refit fixed-weight contrasts.
No retraining, rematching or selection. This diagnostic does not change the set of 77 hypothesis tests.
"""

from support import *
import argparse, os

V = OUT


def prediction(g):
    x = g.value0.to_numpy()
    gain = x - g.value1.to_numpy()
    labels, ix = np.unique(g.UNITID, return_inverse=True)
    # Cluster residual sums after a deletion, with the mean recomputed.
    n = np.bincount(ix)
    left = np.bincount(ix, weights=x)
    delta = np.bincount(ix, weights=gain)
    b = 100 * (delta.sum() - delta) / (left.sum() - left)
    one = []
    for boundary, sign in ((-0.01, 1), (0.01, -1)):
        z = sign * (delta - boundary * left)
        rest = z.sum() - z
        m = rest / (len(x) - n)
        ss = z @ z - z * z - 2 * m * (n @ z - n * z) + m * m * (n @ n - n * n)
        t = rest / np.sqrt(ss * (len(n) - 1) / (len(n) - 2))
        one.append(stats.t.sf(t, len(n) - 2))
    # Independent check by dropping from the original paired rows for three positions.
    for j in [0, len(n) // 2, len(n) - 1]:
        keep = ix != j
        assert abs(100 * gain[keep].mean() / x[keep].mean() - b[j]) < 1e-10
        for k, (threshold, sign) in enumerate([(-0.01, 1), (0.01, -1)]):
            s = pd.Series(sign * (gain[keep] - x[keep] * threshold))
            centered = (s - s.mean()).groupby(ix[keep]).sum()
            ts = s.sum() / np.sqrt((centered**2).sum() * len(centered) / (len(centered) - 1))
            assert np.isclose(one[k][j], stats.t.sf(ts, len(centered) - 1), atol=1e-18, rtol=1e-9)
    return labels, n, b, np.maximum(*one), np.full(len(n), 1)


def design(i, g):
    from models import controls

    const = np.ones(len(g))
    if i == "II4":
        return const[:, None], 0
    if i.startswith("IV"):
        z = pd.get_dummies(g.year, drop_first=True, dtype=float)
    elif i.startswith("III"):
        z = pd.get_dummies(g.year.astype(str) + "/" + g.SECTOR.astype(str), drop_first=True, dtype=float)
    elif i.startswith("II"):
        z = controls(g, plus=[] if i == "II7" else ["Q10"])
    else:
        raise KeyError(i)
    return np.column_stack([const, g.exposure if i == "II7" else g.label, z]), 1


def fitted(i, g, ref):
    design_base, j = design(i, g)
    w = np.sqrt(g.w.to_numpy())
    y = w * g.outcome.to_numpy()
    x = design_base * w[:, None]
    scale = np.linalg.norm(x, axis=0)
    x = x / scale
    coeff = np.linalg.lstsq(x, y, rcond=None)
    assert coeff[2] == x.shape[1] and abs(coeff[0][j] / scale[j] - ref) < 1e-9
    labels, ix = np.unique(g.UNITID, return_inverse=True)
    betas = []
    rk = []
    for index in range(len(labels)):
        good = ix != index
        vals, _, rank, _ = np.linalg.lstsq(x[good], y[good], rcond=None)
        # An empty FE stratum may be omitted if the desired coefficient remains estimable.
        if rank < x.shape[1]:
            a = np.zeros(x.shape[1])
            a[j] = 1
            assert np.allclose(a @ np.linalg.pinv(x[good]) @ x[good], a, atol=1e-8), (i, index)
        betas.append(vals[j] / scale[j])
        rk.append(rank)
    return labels, np.bincount(ix), np.array(betas), np.full(len(labels), np.nan), np.array(rk)


def main(record):
    paper = read("paper_results.csv", OUT)
    samples = read("paper_samples.parquet", OUT)
    attrs = read("study.parquet")
    details = []
    summary = []
    for item in paper[paper.role.eq("main")].itertuples():
        i = item.id
        g = samples[(samples.id == i) & (samples.spec == "main")].copy()
        g = g.merge(
            attrs[KEY + ["SECTOR", "OBEREG", "Q10"] + importlib.import_module("models").RICH],
            on=KEY,
            validate="1:1",
        )
        assert len(g) == item.n
        if i == "I1":
            ids, n, b, p, rk = prediction(g)
        else:
            ids, n, b, p, rk = fitted(i, g, item.estimate)
        assert len(b) == item.schools and np.isfinite(b).all()
        diff = b - item.estimate
        m = len(b)
        jk = np.sqrt(((b - b.mean()) ** 2).sum() * (m - 1) / m)
        violated = (np.abs(b) >= 1) | (p > 0.05) if i == "I1" else b * item.estimate <= 0
        details.append(
            pd.DataFrame(
                dict(
                    id=i,
                    dropped_UNITID=ids,
                    removed_rows=n,
                    remaining_rows=len(g) - n,
                    remaining_schools=m - 1,
                    estimate=b,
                    change=diff,
                    abs_change_in_SE=np.abs(diff) / item.se,
                    tost_p=p,
                    rank=rk,
                    flag=violated,
                )
            )
        )
        full_rank = 1 if i == "I1" else design(i, g)[0].shape[1]
        rec = dict(
            id=i,
            n=item.n,
            schools=m,
            full=item.estimate,
            full_se=item.se,
            minimum=b.min(),
            maximum=b.max(),
            max_abs_change=max(abs(diff)),
            max_in_SE=max(abs(diff)) / item.se,
            jackknife_se=jk,
            jackknife_to_full_se=jk / item.se,
            max_tost_p=p.max() if i == "I1" else np.nan,
            full_rank=full_rank,
            rank_loss_count=int((rk < full_rank).sum()),
            sign_or_equivalence_flags=int(violated.sum()),
        )
        summary.append(rec)
        print(
            i,
            m,
            round(b.min(), 6),
            round(b.max(), 6),
            round(rec["max_in_SE"], 5),
            "rank loss",
            rec["rank_loss_count"],
            "flags",
            rec["sign_or_equivalence_flags"],
            flush=True,
        )
    for name, frame in [
        ("influence_summary", pd.DataFrame(summary)),
        ("influence_values", pd.concat(details, ignore_index=True)),
    ]:
        assert frame.notna().any(axis=0).all()
        if record:
            write(frame, name + ".csv", V)
        else:
            ref = read(name + ".csv", V)
            pd.testing.assert_frame_equal(frame, ref, check_dtype=False, atol=1e-10, rtol=1e-9)
        print(name, len(frame))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--record",
        action="store_true",
        help="Write the post-report diagnostic after the estimates were frozen.",
    )
    main(ap.parse_args().record)
