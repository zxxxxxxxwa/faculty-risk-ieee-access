"""Reconstruct predictors without any model imports. No follow-up or label file is opened.
The column order is part of the frozen split-candidate randomization. Store the unscaled inputs.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from paths import OUT

KEY = ["UNITID", "year"]


def build(d):
    assert not d.duplicated(KEY).any()
    assert not ({"Y", "scorable", "F_h2", "S_h2", "loss_reason"} & set(d))
    values = {}
    details = []

    def add(name, x, title, source, rule, clip=False, group="shared"):
        assert name not in values and len(x) == len(d)
        values[name] = np.asarray(x, dtype=float)
        assert np.isfinite(values[name]).all()
        details.append(
            dict(
                position=len(details) + 1,
                feature=name,
                group=group,
                trim=clip,
                title=title,
                baseline_columns=source,
                definition=rule,
                n=len(d),
                min_raw=np.min(values[name]),
                max_raw=np.max(values[name]),
            )
        )

    def a(s):
        return d[s].to_numpy(dtype=float)

    def prior(s):
        return a(s + "_lag")

    def growth(c, title):
        x = a(c)
        u = prior(c)
        scale = np.abs(x) + np.abs(u)
        g = np.divide(2 * (x - u), scale, out=np.zeros_like(x), where=scale > 0)
        add(
            "growth_" + c,
            g,
            title + "同比",
            f"{c}, {c}_lag",
            "2 × (当期 − 前期) / (|当期| + |前期|)，分母为零记 0",
            True,
        )

    for k, t in [("F", "全职师资"), ("S", "全日制学生"), ("PT", "兼职教学人员")]:
        add("log_" + k, np.log1p(a(k)), t + "人数对数", k, "ln(1 + 人数)", True)
        growth(k, t)
    for k, t in [("T", "已获终身教职"), ("K", "在轨未获终身教职"), ("N", "非终身轨")]:
        frac = a(k) / a("F")
        add("fraction_" + k, frac, t + "占比", k + ", F", k + " / F")
        add(
            "change_" + k,
            frac - prior(k) / prior("F"),
            t + "占比同比差",
            f"{k}, F, {k}_lag, F_lag",
            f"{k} / F − {k}_lag / F_lag",
            True,
        )
    for k, t in [("tuition", "净学杂费"), ("state", "州拨款"), ("instruction", "教学支出")]:
        add(
            "amount_" + k,
            np.arcsinh(a(k) / 1000),
            t + "反双曲正弦",
            k,
            "asinh(当期名义美元 / 1000)",
            True,
        )
        growth(k, t)
    F, S, PT = a("F"), a("S"), a("PT")
    add("students_per_F", np.log1p(S / F), "生师比对数", "S, F", "ln(1 + S / F)", True)
    add("PT_fraction", PT / (PT + F), "兼职相对规模", "PT, F", "PT / (PT + F)，PT 含无教师身份者")
    add(
        "tuition_per_S",
        np.arcsinh((a("tuition") / S) / 1000),
        "生均净学杂费",
        "tuition, S",
        "asinh(tuition / S / 1000)",
        True,
    )
    add(
        "instruction_per_F",
        np.arcsinh((a("instruction") / F) / 1000),
        "师均教学支出",
        "instruction, F",
        "asinh(instruction / F / 1000)",
        True,
    )
    den = abs(a("tuition")) + abs(a("state"))
    add(
        "state_fraction",
        a("state") / np.where(den == 0, 1, den),
        "州拨款相对规模",
        "state, tuition",
        "state / (|tuition| + |state|)，分母为零记 0",
    )
    for k, raw, code, title in [
        ("public", "SECTOR", 1, "公立"),
        ("gasb", "FORM_F", 4, "GASB 会计制式"),
        ("medical", "MEDICAL", 1, "授予医学学位"),
    ]:
        add(k, a(raw) == code, title, raw, f"{raw} = {code}")
    for code, title in enumerate(["城市", "郊区", "镇"], 1):
        add(
            f"locale_{code}",
            np.floor(a("LOCALE") / 10) == code,
            title,
            "LOCALE",
            f"LOCALE 的十位数为 {code}",
        )
    add(
        "doctorate",
        np.isin(a("HDEGOFR1"), [11, 12, 13, 14]),
        "最高学位为博士类别",
        "HDEGOFR1",
        "HDEGOFR1 为 11、12、13 或 14",
    )
    add("masters", a("HDEGOFR1") == 20, "最高学位为硕士", "HDEGOFR1", "HDEGOFR1 = 20")
    for j in range(1, 8):
        add(f"region_{j}", a("OBEREG") == j, f"地理大区 {j}", "OBEREG", f"OBEREG = {j}，参照为第 8 区")
    assert len(details) == 38
    add("share_annual", a("annual") / a("N"), "年度合同占比", "annual, N", "annual / N", group="split")
    add("share_short", a("short") / a("N"), "不足一年合同占比", "short, N", "short / N", group="split")
    f = np.log(F / prior("F"))
    s = np.log(S / prior("S"))
    i = np.arcsinh(a("instruction") / 1000) - np.arcsinh(prior("instruction") / 1000)
    k, n, t = [a(c) - prior(c) for c in "KNT"]
    c = (F + 19) // 20
    assert np.all(c == np.ceil(F * 0.05))

    def tree(name, x, title, source, rule):
        add("growth_" + name, x, title, source, rule, True, "tree_A")

    tree("F_S_gap", f - s, "师资与入学对数增速差", "F, F_lag, S, S_lag", "ln(F/F_lag) − ln(S/S_lag)")
    tree(
        "F_I_gap",
        f - i,
        "师资与教学支出变化差",
        "F, F_lag, instruction, instruction_lag",
        "ln(F/F_lag) − (asinh(instruction/1000) − asinh(instruction_lag/1000))",
    )
    for name, rate, title in [("F", f, "师资"), ("S", s, "学生")]:
        tree(
            name + "_abs",
            abs(rate),
            title + "变动绝对幅度",
            f"{name}, {name}_lag",
            f"|ln({name}/{name}_lag)|",
        )
    tree(
        "total_churn",
        (abs(n) + abs(t) + abs(k)) / F,
        "三类职轨人数净变动的绝对值之和除以师资人数",
        "N, N_lag, T, T_lag, K, K_lag, F",
        "(|N−N_lag| + |T−T_lag| + |K−K_lag|) / F",
    )
    tree("N_scaled", n / c, "非终身轨变动相对门槛", "N, N_lag, F", "(N−N_lag) / ceil(F/20)")
    tree(
        "TK_scaled",
        (t + k) / c,
        "终身轨合计变动相对门槛",
        "T, T_lag, K, K_lag, F",
        "(T+K−T_lag−K_lag) / ceil(F/20)",
    )
    tree(
        "F_overhang",
        np.minimum(f, -s),
        "师资上升与学生下降中较小一侧",
        "F, F_lag, S, S_lag",
        "min(ln(F/F_lag), −ln(S/S_lag))",
    )
    tree(
        "volatility",
        np.maximum(abs(f), abs(s)),
        "师生较大一侧的变动幅度",
        "F, F_lag, S, S_lag",
        "max(|ln(F/F_lag)|, |ln(S/S_lag)|)",
    )
    add(
        "share_year_or_less",
        (a("annual") + a("short")) / a("N"),
        "年度及不足一年合同占比",
        "annual, short, N",
        "(annual + short) / N，仅在合并规格使用",
        group="merged",
    )
    assert len(details) == 50
    for k in ["share_annual", "share_short", "share_year_or_less"]:
        np.testing.assert_array_equal(d[k], values[k])
    return pd.concat([d[KEY].reset_index(drop=True), pd.DataFrame(values)], axis=1), pd.DataFrame(
        details
    )


def main():
    d = pd.read_parquet(OUT / "baseline.parquet").sort_values(KEY).reset_index(drop=True)
    x, meta = build(d)
    x.to_parquet(OUT / "model_inputs.parquet", index=False)
    meta.to_csv(OUT / "predictor_dictionary.csv", index=False, lineterminator="\n", float_format="%.17g")
    print("Preprocessing inputs", x.shape, "groups", meta.groupby("group").size().to_dict())


if __name__ == "__main__":
    main()
