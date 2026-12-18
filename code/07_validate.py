"""Factorial ablations, paired comparator predictions, and non-selection stability diagnostics."""

from dataclasses import replace
import argparse
from joblib import Parallel, delayed, parallel_config
from dtrf import *
from classical import estimator, configs
from sklearn.metrics import roc_auc_score, average_precision_score


def one_fold(d, train, valid, scenario, seed, full):
    Xtr = d.iloc[train]
    test = d.iloc[valid]
    assert not set(Xtr.UNITID) & set(test.UNITID)
    o = run(Xtr, test, return_all=full, config=replace(CONFIG, seed=seed))
    if not full:
        x, z = normalize(expansion(Xtr), expansion(test))
        model = estimator("RF", configs()["RF"][2]).set_params(random_state=seed)
        model.fit(x, Xtr.Y.to_numpy(dtype=int))
        o["RF_03"] = model.predict_proba(z)[:, 1]
    o.index = valid
    print("finished", scenario, valid[0], len(test), flush=True)
    return o


def measures(d, key, vec, kind, new):
    y = d.Y.to_numpy(dtype=int)
    b = loss(y, vec)
    delta = (y - vec) ** 2 - (y - new) ** 2
    foldid = dev_keys(d).fold.to_numpy()
    return dict(
        type=kind,
        model=key,
        n=len(y),
        schools=d.UNITID.nunique(),
        events=y.sum(),
        Brier=b,
        gain=delta.mean(),
        relative_pct=100 * delta.mean() / b,
        auc=roc_auc_score(y, vec),
        ap=average_precision_score(y, vec),
        mean_p=np.mean(vec),
        keys_sha256=cfg_hash(d),
        **{f"fold_{i}": loss(y[foldid == i], vec[foldid == i]) for i in range(1, 6)},
    )


def audit(d, info, output):
    o = output.copy()
    full = o.p.to_numpy()
    # Only the five reported blends, using the same held-out branch probabilities.
    early = info.copy()
    rows = []
    tree = "joint_30_1"
    link = "gap0_C0.01_band5_coupled"
    for w in [0, 0.25, 0.5, 0.75, 1.0]:
        p = o.p_tree.to_numpy() * (1 - w) + w * o.p_expert.to_numpy()
        key = f"{tree}_{link}_{w}"
        early[key] = p
        y = d.Y.to_numpy(dtype=int)
        rows.append(
            dict(
                model=key,
                tree=tree,
                other=link,
                w=w,
                n=len(y),
                Brier=loss(y, p),
                mean_p=np.mean(p),
                **{"fold_" + str(i + 1): loss(y[te], p[te]) for i, (_, te) in enumerate(splits(d))},
            )
        )
    early.to_parquet(RES / "fusion_oof.parquet", index=False)
    save_csv(pd.DataFrame(rows), "fusion_grid.csv", RES)
    classic = pd.read_parquet(RES / "classics_oof.parquet")
    assert info.equals(early[info.columns]) and info.equals(classic[info.columns])
    assert np.allclose(full, early["joint_30_1_gap0_C0.01_band5_coupled_0.25"], rtol=0, atol=1e-14)
    assert np.array_equal(full, o.M1111.to_numpy())
    best = pd.read_csv(RES / "classics_best.csv")
    compare = [measures(d, "DTRF", full, "complete", full)]
    for k in best.model:
        o[k] = classic[k]
        compare.append(measures(d, k, classic[k].to_numpy(), "classic", full))
    for k in [
        c
        for c in o
        if (c.startswith("M") and c != "M1111")
        or c in ["tree_only", "expert_only"]
        or c.startswith("alt_")
    ]:
        compare.append(
            measures(d, k, o[k].to_numpy(), "replacement" if k.startswith("alt_") else "ablation", full)
        )
    pd.concat([info, o], axis=1).to_parquet(RES / "validation_predictions.parquet", index=False)
    v = pd.DataFrame(compare)
    save_csv(v, "validation.csv", RES)
    print(v[["model", "Brier", "gain", "relative_pct"]].to_string(index=False), flush=True)
    print("all gains > 0 excluding full:", v.loc[v.type != "complete", "gain"].gt(0).all(), flush=True)
    return o


def main(jobs):
    d = load_dev()
    info = dev_keys(d)
    folds = splits(d)
    with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
        outputs = Parallel()(delayed(one_fold)(d, tr, te, "main", SEED, True) for tr, te in folds)
    o = audit(d, info, pd.concat(outputs).sort_index())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3)
    main(parser.parse_args().jobs)
