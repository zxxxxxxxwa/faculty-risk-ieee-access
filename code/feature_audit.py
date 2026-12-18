"""Check the interpretation of the A-off comparison, with B, C and D left on.

Development only. Keep all fitted OOF probabilities from the logistic branch fixed. Rebuild
the two forest predictions at the integer candidate counts implied by sqrt, then turn off A
with the full model's candidate count. No search and no use of the temporal evaluation.
"""

import hashlib
import json
from sklearn.ensemble import RandomForestRegressor
from dtrf import CONFIG, inputs, margins, events
from design import load_dev, dev_keys, splits, normalize, RES, pd, np, loss


def check_a():
    dev = load_dev()
    keys = dev_keys(dev)
    oof = pd.read_parquet(RES / "validation_predictions.parquet")
    pd.testing.assert_frame_equal(keys, oof[keys.columns])
    assert dev.year.max() == 2015 and len(dev) == 3438
    choices = [("full_7", True, 7), ("without_A_6", False, 6), ("without_A_7", False, 7)]
    out = pd.DataFrame(np.nan, index=dev.index, columns=[s for s, _, _ in choices])
    for fold, (train, valid) in enumerate(splits(dev), 1):
        assert oof.fold.iloc[valid].eq(fold).all()
        a, b = dev.iloc[train], dev.iloc[valid]
        assert not set(a.UNITID).intersection(b.UNITID)
        target = np.column_stack([events(a)[0].astype(float), np.clip(0.5 + margins(a)[2] / 10, 0, 1)])
        for name, keep, count in choices:
            x, z = normalize(inputs(a, "split", keep), inputs(b, "split", keep))
            assert len(x.columns) == (49 if keep else 40)
            forest = RandomForestRegressor(
                n_estimators=500,
                min_samples_leaf=CONFIG.leaf,
                max_features=count,
                random_state=CONFIG.seed,
                n_jobs=1,
            )
            branch = forest.fit(x, target).predict(z)[:, 0]
            out.loc[valid, name] = (1 - CONFIG.blend) * branch + CONFIG.blend * oof.p_expert.iloc[
                valid
            ].to_numpy()
    assert np.isfinite(out.to_numpy()).all()
    np.testing.assert_allclose(out.full_7, oof.p, atol=1e-14, rtol=0)
    np.testing.assert_allclose(out.without_A_6, oof.M0111, atol=1e-14, rtol=0)
    pd.concat([keys, out], axis=1).to_parquet(RES / "candidate_dev_predictions.parquet", index=False)
    brier = {k: loss(dev.Y, out[k]) for k in out}
    fixed = brier["without_A_7"] - brier["full_7"]
    count = brier["without_A_6"] - brier["without_A_7"]
    registered = brier["without_A_6"] - brier["full_7"]
    np.testing.assert_allclose(fixed + count, registered, rtol=0, atol=1e-16)
    by_fold = []
    for fold in range(1, 6):
        mask = keys.fold.eq(fold)
        by_fold.append({k: loss(dev.Y[mask], out.loc[mask, k]) for k in out})
    return dict(
        n=len(keys),
        events=int(dev.Y.sum()),
        institutions=dev.UNITID.nunique(),
        brier=brier,
        by_fold=by_fold,
        registered_A_contrast=registered,
        fixed_7_A_contrast=fixed,
        candidate_count_contrast_without_A=count,
        without_A_7_sha256=hashlib.sha256(out.without_A_7.to_numpy(dtype="<f8").tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    (RES / "candidate_audit.json").write_text(json.dumps(check_a(), indent=2) + "\n")
