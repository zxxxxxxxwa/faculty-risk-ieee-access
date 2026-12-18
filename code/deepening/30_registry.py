"""Explicit publication roster. The 77 main tests define the joint correction.
Cross-family 77-test Holm is a sensitivity. A check never promotes a main test.
"""

from support import *

SIZES = {
    "I": 2,
    "IIa": 4,
    "IIb": 4,
    "IIc": 4,
    "IId": 5,
    "IIe": 3,
    "III": 4,
    "IIIb": 4,
    "IIIc": 3,
    "IVa": 12,
    "IVb": 8,
    "IVc": 12,
    "IVd": 12,
}
FILES = {
    "I": "I_primary",
    "IIa": "II_estimates",
    "IIb": "II_estimates",
    "IIc": "II_estimates",
    "IId": "II_follow",
    "IIe": "II_change",
    "III": "III_estimates",
    "IIIb": "III_parts",
    "IIIc": "IIIc_estimates",
    "IVa": "IV_estimates",
    "IVb": "IV_estimates",
    "IVc": "IV_follow",
    "IVd": "IV_follow",
}
A = ["two_year", "strict", "large20"]
B = ["strict", "all_controls", "growth"]
C = ["strict", "min20", "definition"]
CHARS = ["estimate", "se", "lo", "hi", "p"]
# Unique ID, family, test, display label, units, three pressure tests, group 0, group 1, analysis file.
F100 = "人／百名基期教师／年"
OWN = "人／各轨基期百人／年"
R0 = "其他学生达标校年"
R1 = "持续减员校年"
P = "百分点"
ROSTER = [
    (
        "I1",
        "I",
        "log_equivalence",
        "对数损失相对改善",
        "%",
        ["merged", "enrollment100", "faculty100"],
        "基础臂",
        "合同臂",
        "02_metrics.py",
    ),
    ("II1", "IIc", "hr_F", "全职教师新聘率", F100, A, R0, R1, "05_process.py"),
    ("II2", "IIc", "hr_N", "非终身轨新聘率", F100, A, R0, R1, "05_process.py"),
    ("II3", "IIc", "hr_J", "终身及在轨新聘率", F100, A, R0, R1, "05_process.py"),
    (
        "II4",
        "IIc",
        "own_NJ",
        "两轨按各自基数的新聘率差",
        OWN,
        A,
        "终身及在轨",
        "非终身轨",
        "05_process.py",
    ),
    (
        "II5",
        "IIe",
        "change_F",
        "全职新聘率的前后变化",
        F100,
        ["strict", "bounded", "two_pre"],
        R0,
        R1,
        "25_flow_change.py",
    ),
    (
        "II6",
        "IId",
        "AL_minus_other",
        "两类非终身轨新聘率之差",
        F100,
        ["strict", "large", "two_year"],
        R0,
        R1,
        "08_process_follow.py",
    ),
    (
        "II7",
        "IId",
        "persistence",
        "新聘合同与基期合同构成的关联",
        "百分点／基期占比提高10点",
        ["strict", "large", "twenty"],
        "",
        "",
        "08_process_follow.py",
    ),
    (
        "III1",
        "III",
        "ratio",
        "官方生师比的变化",
        "折合学生／折合教学人员",
        B,
        "匹配对照",
        R1,
        "11_events.py",
    ),
    ("III2", "III", "pt_share", "兼职折算占比的变化", P, B, "匹配对照", R1, "11_events.py"),
    (
        "III3",
        "IIIb",
        "FT_component",
        "全职端对兼职折算占比变化的贡献",
        P,
        B,
        "匹配对照",
        R1,
        "12_mechanisms.py",
    ),
    ("III4", "IIIb", "share_N", "非终身轨占比的下降幅度", P, B, "匹配对照", R1, "12_mechanisms.py"),
    (
        "III5",
        "IIIc",
        "credit_per_staff",
        "每单位折算教学人员对应的全年学生学分变化",
        "对数点",
        B,
        "匹配对照",
        R1,
        "22_activity_effects.py",
    ),
    (
        "IV1",
        "IVc",
        "phd_own_NJ",
        "两轨新聘率差的校类差异",
        OWN,
        C,
        "其他已分类",
        "博士类",
        "18_group_follow.py",
    ),
    (
        "IV2",
        "IVc",
        "private_own_NJ",
        "两轨新聘率差的管理类型差异",
        OWN,
        C,
        "公立",
        "私立非营利",
        "18_group_follow.py",
    ),
]


def table(name):
    return read(name + ".csv", OUT)


def adjust_hand(p):
    a = np.asarray(p, dtype=float)
    assert np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all()
    order = sorted(range(len(a)), key=lambda j: a[j])
    out = np.zeros(len(a))
    past = 0
    for j, i in enumerate(order):
        past = max(past, (len(order) - j) * a[i])
        out[i] = min(1.0, past)
    return out


def arm_losses(spec):
    # School CR1 confidence intervals for arm means. Ratio uses the paired equation instead.
    d = read("paired_predictions.parquet", OLD).sort_values(KEY)
    a = d[(d.scenario == spec) & d.scorable]
    info = {}
    for j in range(2):
        v = -(a.y * np.log(a["p" + str(j)]) + (1 - a.y) * np.log(1 - a["p" + str(j)]))
        mu = v.mean()
        sg = (v - mu).groupby(a.UNITID).sum()
        sd = np.linalg.norm(sg) * np.sqrt(len(sg) / (len(sg) - 1)) / len(v)
        z = linear_stat(mu, sd, len(sg))
        for c in CHARS[:-1]:
            info["g" + str(j) + "_" + c] = z[c]
    return info


def all_tests():
    parts = []
    for fam, n in SIZES.items():
        a = table(FILES[fam])
        a = a[(a.family == fam) & a.role.eq("main")].copy()
        assert (
            len(a) == n
            and a.test.nunique() == n
            and np.allclose(adjust_hand(a.p), a.holm, rtol=2e-12, atol=0)
        )
        parts.append(
            a[["family", "test", "n", "schools", "estimate", "se", "lo", "hi", "p", "holm"]].assign(
                n_family=n, source=FILES[fam] + ".csv"
            )
        )
    t = pd.concat(parts, ignore_index=True)
    assert len(t) == 77 and not t.duplicated(["family", "test"]).any()
    t["holm77"] = adjust_hand(t.p)
    iv = t.family.str.startswith("IV")
    t.loc[iv, "holm44"] = adjust_hand(t.loc[iv, "p"])
    check = table("IV_all").merge(t[iv], on=["family", "test"], validate="1:1")
    assert np.allclose(check.holm44_x, check.holm44_y, rtol=2e-12, atol=0)
    return t


def assemble(a):
    registry = []
    for ID, fam, test, name, units, variants, base, case, code in ROSTER:
        t = table(FILES[fam])
        z = t[(t.family == fam) & (t.test == test)]
        meta = a[(a.family == fam) & (a.test == test)].iloc[0]
        for k, s in enumerate(["main", *variants]):
            sub = z[z.spec.eq(s)]
            assert len(sub) == 1, (test, s)
            v = sub.iloc[0]
            assert v.role == ("main" if k == 0 else "check")
            row = dict(
                id=ID,
                family=fam,
                test=test,
                title=name,
                unit=units,
                stage="预定" if fam in ("I", "IIc", "III") else "探索",
                role=v.role,
                ordering=k,
                spec=s,
                comparison0=base,
                comparison1=case,
                start=int(v.get("first", 2018)),
                end=int(v.get("last", 2021)),
                n=int(v.n),
                schools=int(v.schools),
                cluster=v.get("cluster", "UNITID"),
                clusters=int(v.get("clusters", v.schools)),
                n0=np.nan,
                n1=np.nan,
                **{q: v[q] for q in CHARS},
                holm=v.holm if k == 0 else np.nan,
                holm44=meta.holm44 if k == 0 else np.nan,
                holm77=meta.holm77 if k == 0 else np.nan,
                source=FILES[fam] + ".csv",
                script=code,
                hypothesis="TOST_1pct" if fam == "I" else "difference_vs0",
            )
            if fam == "I":
                row.update(n0=int(v.n), n1=int(v.n), **arm_losses(s))
                row["events"] = int(v.events)
                assert v.lo > -1 and v.hi < 1 and v.p <= 0.10
            else:
                if fam.startswith("III"):
                    tags = ["C_", "T_"]
                    row.update(n0=int(v.n_C), n1=int(v.n_T), events=int(v.n_T))
                elif fam.startswith("IV"):
                    tags = ["g0_", "g1_"]
                    row.update(n0=int(v.n0), n1=int(v.n1), events=int(v.events0 + v.events1))
                elif test == "persistence":
                    tags = []
                    row.update(events=int(v.events))
                else:
                    tags = ["ref_", "event_"]
                    row.update(events=int(v.events))
                    if test == "own_NJ":
                        row.update(n0=int(v.n), n1=int(v.n))
                    else:
                        row.update(n0=int(v.ref_n), n1=int(v.event_n))
                for j, key in enumerate(tags):
                    for c in CHARS[:-1]:
                        row["g" + str(j) + "_" + c] = v[key + c]
                if tags:
                    assert abs(row["g1_estimate"] - row["g0_estimate"] - v.estimate) < 1e-8
                assert np.sign(v.estimate) == np.sign(meta.estimate) and v.p < 0.10
            if k == 0:
                assert v.holm < 0.10 and meta.holm77 < 0.10
                if fam == "IVc":
                    assert meta.holm44 < 0.10
            registry.append(row)
    r = pd.DataFrame(registry)
    assert r.id.nunique() == 15 and r.groupby("id").size().eq(4).all()
    return r


def main():
    a = all_tests()
    z = assemble(a)
    official = z[z.role.eq("main")][["family", "test", "id"]]
    t = a.merge(official, on=["family", "test"], how="left", validate="1:1")
    t["published"] = t.id.notna()
    write(t, "all_77.csv")
    write(z, "paper_results.csv")
    print(
        z[z.role == "main"][["id", "test", "n", "schools", "estimate", "p", "holm", "holm77"]].to_string(
            index=False
        )
    )
    # Auxiliary decompositions use the same contrasts and samples.
    sub = table("II_follow_detail")
    sub = sub[(sub.test == "AL_minus_other") & sub.spec.isin(z[z.id == "II6"].spec)]
    assert len(sub) == 8
    write(sub, "paper_hire_components.csv")
    cells = []
    for name in ["II_account_ratio", "III_FT_ratio"]:
        for v in table(name).to_dict(orient="records"):
            if v["spec"] not in (["main"] + A if name.startswith("II_") else ["main"] + B):
                continue
            cells.append(dict(source=name + ".csv", id="II1" if name.startswith("II_") else "III3", **v))
    assert len(cells) == 8
    write(cells, "paper_ratios.csv")


if __name__ == "__main__":
    main()
