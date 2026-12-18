"""Post-lock implementation diagnostic. Use the same integer mtry on both arms.
Also reconstruct the predictions implicit in the frozen sqrt rule, without changing it.
"""

from importlib import import_module
from sklearn.ensemble import RandomForestRegressor
from dtrf import inputs, normalize, events, margins, CONFIG
from inference import *


def main():
    load = import_module("09_forecast").read_asof
    saved = pd.read_parquet(RES / "issued_main.parquet")
    records = []
    out = []
    for b in range(2018, 2022):
        train, current = load(b)
        issued = saved.loc[saved.year.eq(b)].reset_index(drop=True)
        assert current[KEY].equals(issued[KEY])
        pred = current[KEY].copy()
        label = events(train)[0].astype(float)
        soft = np.clip(0.5 + margins(train)[2] / 10, 0, 1)
        y = np.column_stack([label, soft])
        for mode in ["none", "split"]:
            x, z = normalize(inputs(train, mode, True), inputs(current, mode, True))
            for k in [6, 7]:
                rf = RandomForestRegressor(
                    n_estimators=500,
                    max_features=k,
                    min_samples_leaf=30,
                    n_jobs=1,
                    random_state=CONFIG.seed,
                )
                p = rf.fit(x, y).predict(z)[:, 0]
                combined = 0.75 * p + 0.25 * issued["p_expert_" + mode].to_numpy()
                pred[f"p_{mode}_{k}"] = combined
                if k == int(np.sqrt(x.shape[1])):
                    np.testing.assert_allclose(combined, issued["p_" + mode], atol=1e-13, rtol=0)
        out.append(pred)
        print("same mtry", b, flush=True)
    pred = pd.concat(out, ignore_index=True)
    pred.to_parquet(RES / "candidate_count_predictions.parquet", index=False)
    scores = pd.read_parquet(RES / "paired_predictions.parquet")
    s = scores[(scores.scenario == "main") & scores.scorable].merge(pred, on=KEY, validate="1:1")
    for a, b in [(6, 7), (6, 6), (7, 7)]:
        r, _ = paired(s.assign(p0=s[f"p_none_{a}"], p1=s[f"p_split_{b}"]), f"{a}_vs_{b}", reps=NBOOT)
        records.append(r)
    tab = pd.DataFrame(records)
    save_csv(tab, "candidate_count_check.csv", RES)
    print(
        tab[
            [
                "scenario",
                "B0",
                "B1",
                "D",
                "R_pct",
                "boot_R_lo95",
                "boot_R_hi95",
                "p_difference",
                "p_equiv_1",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
