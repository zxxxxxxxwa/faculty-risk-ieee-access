"""Write one UTF-8 CSV per panel in paper order and at paper precision."""

import csv, json, re
import pandas as pd
from reporting import result, WORK, ARCHIVE
from paths import OUT

destination = WORK / "tables"
destination.mkdir(exist_ok=True)


def load(f):
    with result(f + ".csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def start(n, cap, *layout):
    global prefix, index
    prefix = "S" + str(n) if isinstance(n, int) else n
    index = 0
    print(prefix, cap)


def grid(title, hd, rows):
    global index
    index += 1
    header = hd.replace("\\%", "%").replace("\\(", "").replace("\\)", "").split("|")
    with (destination / f"{prefix}_{index}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            if isinstance(row, str):
                continue
            assert len(row) == len(header), title
            writer.writerow(row)


def fl(x, k=3):
    return f"{float(x):.{k}f}"


def pv(x):
    if x == "":
        return "---"
    v = float(x)
    if v >= 0.001 or v == 0:
        return f"{v:.3g}"
    return f"{v:.2e}"


def ci(a, b, k=3, t=1):
    return "[" + fl(float(a) * t, k) + "," + fl(float(b) * t, k) + "]"


def bold(row):
    return row


def hi(j, row):
    return row


ys = ["2018", "2019", "2020", "2021"]
val = [x for x in load("validation") if x["type"] in ["complete", "classic"]]
models = ["DTRF 完整模型", "随机森林", "逻辑回归", "近邻", "梯度提升树", "可解释提升机", "分类与回归树"]
results = load("paper_results")
labels = dict(
    I1="对数损失",
    II1="新聘总量",
    II2="非终身轨",
    II3="终身及在轨",
    II4="轨内基数",
    II5="新聘变化",
    II6="合同差",
    II7="构成斜率",
    III1="生师比",
    III2="兼职份额",
    III3="全职分量",
    III4="非终身轨降幅",
    III5="人均学分",
    IV1="博士分类",
    IV2="公私类型",
)

start("T1", "各项分析的基准年份与样本规模")
dev = pd.read_parquet(OUT / "development.parquet")
rows = [
    [
        "模型开发与交叉验证",
        f"{dev.year.min()}--{dev.year.max()}",
        dev.UNITID.nunique(),
        len(dev),
        int(dev.Y.sum()),
    ]
]
for key, description in zip(
    ["I1", "II1", "IV2", "III2", "III1", "III5"],
    [
        "跨年预测与合同信息比较",
        "新聘规模与职轨构成",
        "学校类型与职轨新聘率差",
        "教学人员构成",
        "官方生师比",
        "全年注册学分与教学人员之比",
    ],
):
    v = next(x for x in results if x["id"] == key and x["role"] == "main")
    rows.append([description, v["start"] + "--" + v["end"], v["schools"], v["n"], v["events"]])
grid("样本", "分析内容|基准秋季|学校数|校年数|持续减员校年数", rows)
start("T2", "七种模型在开发样本与留出年份中的预测表现")
time = {(x["method"], x["period"]): x for x in load("oot_performance")}
bands = {x["comparator"]: x for x in load("method_intervals") if x["period"] == "oot"}
rows = []
for j, x in enumerate(val):
    z = time[x["model"].split("_")[0], "pool"]
    band = "---"
    if j:
        v = bands[x["model"]]
        band = fl(100 * float(v["R"])) + " " + ci(v["R_bonf_lo"], v["R_bonf_hi"], 3, 100)
    rows.append([models[j], fl(x["Brier"], 8), fl(z["Brier"], 8), band, fl(z["auc"], 4), fl(z["AP"], 4)])
grid("模型", "模型|开发 Brier|跨年 Brier|改善及同时95%区间（%）|AUC|AP", rows)
start("T3", "开发期组件、分支与联合概率算法")
scores = {x["model"]: x for x in load("validation")}
scores["M1111"] = scores["DTRF"]
codes = ["11", "10", "01", "00"]
grid(
    "消融",
    "树分支设置|C、D 均保留|仅保留 C|仅保留 D|均移除",
    [
        [label] + [fl(scores["M" + a + b]["Brier"], 8) for b in codes]
        for a, label in zip(codes, ["A、B 均保留", "仅保留 A", "仅保留 B", "均移除"])
    ],
)
rows = []
for key, label in zip(
    ["DTRF", "tree_only", "expert_only", "alt_rate_product", "alt_symmetric_chain"],
    [models[0], "仅树分支", "仅逻辑分支", "校准后的概率乘积", "双向条件分解的均值"],
):
    x = scores[key]
    rows.append([label, fl(x["Brier"], 8), "0" if key == "DTRF" else "+" + fl(x["gain"], 8)])
grid("分支", "分支与联合概率算法|开发 Brier|相对完整模型的绝对增量", rows)
start(1, "滚动预警的样本、开发期各折误差及分年预测表现", 9, 1.13)
rows = []
for x in load("training_manifest"):
    if x["scenario"] != "main" or x["arm"] != "split":
        continue
    y = x["b"]
    i = int(y)
    z = next(a for a in load("rq1_dtrf_period") if a["period"] == y)
    rows.append(
        [
            y,
            str(i + 2) + "年6月30日",
            x["first_train"] + "--" + x["last_train"],
            x["n_train"],
            x["train_events"],
            str(i + 2) + "、" + str(i + 3),
            x["n_forecast"],
            z["n"],
            int(float(z["events"])),
        ]
    )
grid("滚动训练和评价样本", "基准秋|预警日|训练基准年|训练校年|训练事件|目标秋季|发出|可评分|事件", rows)
grid(
    "开发期按学校分组的五折 Brier 分数",
    "模型|第一折|第二折|第三折|第四折|第五折",
    [hi(j, [models[j]] + [fl(x["fold_" + str(i)], 8) for i in range(1, 6)]) for j, x in enumerate(val)],
)
time = {(x["method"], x["period"]): x for x in load("oot_performance")}
rows = []
rank = []
for j, x in enumerate(val):
    m = x["model"].split("_")[0]
    r = [time[m, y] for y in ys]
    rows.append(
        hi(
            j,
            [models[j]]
            + [fl(a["Brier"], 8) for a in r]
            + [
                str(sum(float(a["Brier"]) > float(time["DTRF", y]["Brier"]) for y, a in zip(ys, r)))
                if j
                else "---"
            ],
        )
    )
    rank.append(hi(j, [models[j]] + [fl(a[k], 4) for k in ("auc", "AP") for a in r]))
grid("留出年份的 Brier 分数", "模型|" + "|".join(ys) + "|DTRF 胜出批数", rows)
grid("留出年份的排序表现", "模型|" + "|".join(k + " " + y[2:] for k in ["AUC", "AP"] for y in ys), rank)
start(2, "开发期最优配置、分支权重与候选变量数的比较", 9.5, 1.25)
best = {x["family"]: x for x in load("shared_features_best")}
rows = [bold([models[0], fl(val[0]["Brier"], 8), "---", fl(val[0]["Brier"], 8), "---"])]
for j, x in enumerate(val[1:], 1):
    z = best[x["model"].split("_")[0]]
    rows.append(
        [
            models[j],
            fl(x["Brier"], 8),
            fl((1 - float(val[0]["Brier"]) / float(x["Brier"])) * 100),
            fl(z["Brier"], 8),
            fl(z["DTRF_improvement_pct"]),
        ]
    )
grid(
    "为对照模型增加相同的九项近期变化指标并重新选参",
    r"模型|原开发 Brier|改善（\%）|共享后 Brier|改善（\%）",
    rows,
)

selected = {x["family"]: x for x in load("classics_best")}
params = {
    "RF": "n_estimators min_samples_leaf max_features",
    "Logit": "C",
    "KNN": "n_neighbors weights",
    "GBDT": "n_estimators max_depth min_samples_leaf learning_rate",
    "EBM": "max_bins max_rounds learning_rate",
    "CART": "max_depth min_samples_leaf",
}


def setting(row):
    a = json.loads(row["params"])
    translate = {"sqrt": "√p", "uniform": "等权", "distance": "距离"}
    return "，".join(translate.get(a[k], str(a[k])) for k in params[row["family"]].split())


grid(
    "两次选参",
    "模型|参数顺序|原输入|共享变化指标后",
    [[models[j], params[k], setting(selected[k]), setting(best[k])] for j, k in enumerate(params, 1)],
)
rows = []
for x in load("fusion_grid"):
    if x["tree"] == "joint_30_1" and x["other"] == "gap0_C0.01_band5_coupled":
        w = float(x["w"])
        r = ["DTRF 完整模型" if w == 0.25 else "权重比较", fl(1 - w, 2), fl(w, 2), fl(x["Brier"], 8)]
        rows.append(bold(r) if w == 0.25 else r)
assert len(rows) == 5
grid("固定两个分支的配置，改变混合权重", "模型|树分支|逻辑分支|开发 Brier", rows)
audit = json.loads(result("candidate_audit.json").read_text())
cand = [audit["brier"], *audit["by_fold"]]
grid(
    "分裂候选数与近期变化指标的联合比较",
    "模型及候选数|合并|第一折|第二折|第三折|第四折|第五折",
    [
        hi(j, [name] + [fl(a[k], 8) for a in cand])
        for j, (name, k) in enumerate(
            [
                ("DTRF 完整模型（7）", "full_7"),
                ("去掉变化指标（7）", "without_A_7"),
                ("去掉变化指标（6）", "without_A_6"),
            ]
        )
    ],
)
sc = {"main": "主分析", "merged": "合并合同", "enrollment100": "学生不降", "faculty100": "全职至少100人"}
brier = load("inference")
logs = {(a["scenario"], a["period"]): a for a in load("I_scores") if a["loss"] == "log"}
start(3, "合同信息与合并预测损失的配对比较及等效检验", 9, 1.02)


def get(x, *keys):
    return [x[k] for k in keys]


a = []
b = []
c = []
e = []
for log in [False, True]:
    for x in brier:
        code = x["scenario"]
        z = logs[code, "pool"] if log else x
        label = ("对数" if log else "平方") + "·" + sc[code]
        a.append(
            [label, *get(z, "n", "schools", "events")]
            + [
                fl(z[k], 8)
                for k in (
                    ["L0", "L1", "difference", "difference_se"] if log else ["B0", "B1", "D", "se_D"]
                )
            ]
        )
        iv = ci(z["lo"], z["hi"], 4) if log else ci(z["boot_R_lo95"], z["boot_R_hi95"], 4, 100)
        eq = ci(z["lo90"], z["hi90"], 4) if log else ci(z["score_R_lo90"], z["score_R_hi90"], 4, 100)
        b.append(
            [
                label,
                fl(z["improve_pct" if log else "R_pct"], 4),
                iv,
                eq,
                pv(z["p_diff" if log else "p_difference"]),
            ]
        )
        c.append(
            [label]
            + [
                pv(z[k])
                for k in (
                    ["left_1", "right_1", "equiv_1", "equiv_05"]
                    if log
                    else ["p_low_1", "p_high_1", "p_equiv_1", "p_equiv_05"]
                )
            ]
        )
        if not log:
            e.append(
                [sc[code]]
                + [
                    pv(x[k])
                    for k in [
                        "holm_difference",
                        "holm_equiv",
                        "holm8_difference",
                        "holm8_equiv",
                        "holm4_equiv_strict",
                    ]
                ]
            )
grid("两套预测的平均损失及绝对改善", "评分与设定|校年|学校|事件|不含合同|含合同|绝对改善|标准误", a)
grid(r"相对改善及其区间（\%）与双侧差异检验", r"评分与设定|改善|95\%区间|90\%区间|双侧 \(p\)", b)
grid(
    r"双单侧检验的原始 \(p\) 值",
    r"评分与设定|下界 \(-1\%\)|上界 \(1\%\)|等效 \(\pm1\%\)|等效 \(\pm0.5\%\)",
    c,
)
grid(r"Brier 检验的 Holm 校正 \(p\) 值", r"设定|预定差异|预定等效|八项差异|八项等效|四项等效（较严）", e)
start(4, "按年配对的预测误差、替代设定与重训结果", 9, 1.08)
per = load("annual_and_ebm")


def score(x, label, log=False):
    z = logs[x["scenario"], x["period"]] if log else x
    iv = ci(z["lo"], z["hi"], 4) if log else ci(z["boot_R_lo95"], z["boot_R_hi95"], 4, 100)
    return [
        label,
        z["n"],
        z["events"],
        fl(z["L0" if log else "B0"], 7),
        fl(z["L1" if log else "B1"], 7),
        fl(z["improve_pct" if log else "R_pct"], 4),
        iv,
        pv(z["p_diff" if log else "p_difference"]),
    ]


hdr = r"条件|校年|事件|不含合同|含合同|改善（\%）|95\%区间（\%）|双侧 \(p\)"
for log in [False, True]:
    grid(
        "逐年对数损失" if log else "逐年 Brier 分数",
        hdr,
        [
            score(x, sc[x["scenario"]] + " " + x["period"], log)
            for x in per
            if x["scenario"] in sc and x["period"] in ys
        ],
    )
rows = [
    score(x, {"6_vs_7": "候选数为6和7", "6_vs_6": "候选数均为6", "7_vs_7": "候选数均为7"}[x["scenario"]])
    for x in load("candidate_count_check")
]
rows.extend(
    score(x, "提升机 " + ("合并" if x["period"] == "pool" else x["period"]))
    for x in per
    if x["scenario"] == "EBM" and not x["period"].startswith("omit")
)
rows.extend(
    score(x, "剔除 " + x["period"][-4:])
    for x in per
    if x["scenario"] == "main" and x["period"].startswith("omit")
)
grid("分裂候选数、可解释提升机与逐年剔除的 Brier 分数", hdr, rows)
rows = []
for x in load("refit_summary"):
    if x["quantity"] != "R":
        continue
    v = x["variation"]
    rs = [float(z["R"]) for z in load("refit_replicates") if z["type"] == v]
    assert len(rs) == int(x["reps"])
    rows.append(
        [
            "更换种子" if v == "seed" else "按校重抽",
            len(rs),
            sum(t > 0 for t in rs),
            sum(t < 0 for t in rs),
        ]
        + [fl(100 * float(x[k]), 4) for k in ["p025", "median", "p975"]]
    )
grid(
    r"重新训练后相对改善的经验分位数（\%）",
    r"重训方式|次数|正值|负值|第2.5百分位|中位数|第97.5百分位",
    rows[::-1],
)
specs = dict(
    main="主分析",
    strict="学生不降",
    all_controls="全部对照",
    growth="平衡学生增幅",
    large20="较大高校",
    large="较大高校",
    two_year="前两年",
    bounded="学生限幅",
    two_pre="双年基期",
    twenty="新聘至少20人",
    min20="各轨至少20人",
    definition="替代设定",
)
start(5, "匹配样本的形成与最大绝对标准化均差", 9.5, 1.28)
sup = load("III_support") + load("IIIc_support")
for name, key in [
    ("人员构成", "pt_share"),
    ("官方生师比", "ratio"),
    ("人均注册学分", "credit_per_staff"),
]:
    rows = []
    for sp in ["main", "strict", "all_controls", "growth"]:
        x = next(a for a in sup if a["outcome"] == key and a["spec"] == sp)
        rows.append(
            [
                specs[sp],
                x["complete_T"],
                x["complete_C"],
                x["no_match"],
                x["n_T"],
                x["n_C"],
                x["n"],
                x["schools"],
                fl(x["max_before"], 4),
                fl(x["max_initial"], 4),
                fl(x["max_final"], 7),
            ]
        )
    grid(name, "设定|可用减员|可用对照|未匹配|纳入减员|纳入对照|校年|学校|匹配前|初匹配|加权后", rows)


def est(x, p=""):
    return fl(x[p + "estimate"]) + " " + ci(x[p + "lo"], x[p + "hi"])


def reg(ids, n):
    rows = []
    levels = []
    adj = []
    for i in ids.split():
        for x in results:
            if x["id"] != i:
                continue
            nm = labels[i]
            sp = specs[x["spec"]]
            if x["spec"] == "main":
                if rows:
                    rows.append(r"\addlinespace[2pt]")
                if levels and i != "II7":
                    levels.append(r"\addlinespace[2pt]")
                adj.append(
                    [nm, pv(x["holm"])] + ([pv(x["holm44"])] if n == 10 else []) + [pv(x["holm77"])]
                )
            else:
                nm = ""
            if i != "II7":
                levels.append([nm, sp, x["n0"], x["n1"], est(x, "g0_"), est(x, "g1_")])
            rows.append(
                [
                    nm,
                    sp,
                    x["n"],
                    x["clusters"],
                    fl(x["estimate"]),
                    fl(x["se"]),
                    ci(x["lo"], x["hi"]),
                    pv(x["p"]),
                ]
            )
    grid(r"各组估计及95\%置信区间", "指标|设定|第0组校年数|第1组校年数|第0组|第1组", levels)
    grid("直接比较的回归系数与聚类推断", r"指标|设定|校年|簇|系数|标准误|95\%区间|原始 \(p\)", rows)
    grid(r"主分析的 Holm 校正 \(p\) 值", "指标|族内" + ("|44项" if n == 10 else "") + "|77项", adj)


start(6, "匹配后两组变化与加权回归的组间变化差", 8.5, 0.96)
reg("III2 III3 III4 III1 III5", 6)
start(7, "兼职折算份额变化的替换顺序、分量和全职分量占比", 9.5, 1.21)
parts = load("III_parts")
for title, ls in [
    ("固定兼职人数时的全职分量", {"FT_first": "先替换全职", "FT_last": "后替换全职"}),
    ("对替换顺序取平均后的两个分量", {"FT_component": "全职人数", "PT_component": "兼职人数"}),
]:
    rows = []
    for key, nm in ls.items():
        for x in parts:
            if x["test"] == key and x["spec"] in ["main", "strict", "all_controls", "growth"]:
                rows.append(
                    [
                        nm,
                        specs[x["spec"]],
                        x["n"],
                        x["schools"],
                        fl(x["estimate"]),
                        fl(x["se"]),
                        ci(x["lo"], x["hi"]),
                        pv(x["p"]),
                    ]
                )
    grid(title, r"分量|设定|校年|学校|系数|标准误|95\%区间|原始 \(p\)", rows)
rat = load("paper_ratios")
grid(
    "全职人数分量占总变化差的比例",
    r"设定|总差|全职分量|兼职分量|比例（\%）|95\%区间（\%）",
    [
        [
            specs[x["spec"]],
            fl(x["total"]),
            fl(x["FT"]),
            fl(x["PT"]),
            fl(x["ratio"], 2),
            ci(x["lo"], x["hi"], 2),
        ]
        for x in rat
        if x["id"] == "III3"
    ],
)
start(8, "新聘水平的调整后差异及净减员差的数量分解", 8.5, 1.0)
reg("II1 II2 II3", 8)
rows = []
for x in rat:
    if x["id"] == "II1":
        rows.append(
            [specs[x["spec"]]]
            + [est(x, k + "_gap_") for k in ["loss", "shortfall", "residual"]]
            + [fl(x["ratio_pct"], 2) + " " + ci(x["ratio_lo"], x["ratio_hi"], 2)]
        )
grid(r"净减员差的分解及95\%区间", r"设定|净减员差|少聘差|余项|比例（\%）", rows)
start(9, "新聘相对基期的变化、合同缺口之差与合同构成斜率", 9, 1.04)
reg("II5 II6 II7", 9)
rows = []
for x in load("paper_hire_components"):
    if x["component"] in ("AL", "other"):
        rows.append(
            [
                "年度及更短" if x["component"] == "AL" else "其他",
                specs[x["spec"]],
                fl(x["ref_estimate"]),
                fl(x["event_estimate"]),
                fl(x["estimate"]),
                fl(x["se"]),
                ci(x["lo"], x["hi"]),
                pv(x["p"]),
            ]
        )
grid(
    "两类非终身轨合同各自的调整后新聘水平和组差",
    r"合同|设定|第0组|第1组|系数|标准误|95\%区间|原始 \(p\)",
    rows,
)
start(10, "两轨新聘率的校内配对差与不同学校类型之间的直接比较", 9.5, 1.16)
reg("II4 IV1 IV2", 10)
start(11, "原始字段、预测概率、配对评分与扩展分析的复算", 9.5, 1.15)

# Historical checks refer to the original distribution, including its own file inventory.
raw = load("independent_raw_check")
dates = load("access_sources")
replay = load("independent_model_check")
copies = load("reproduction_check")
boot = json.loads(result("bootstrap_recheck.json").read_text())
count = lambda rows, k: sum(int(x[k]) for x in rows)
late = sum(x["capture_predates_issue"] == "False" for x in dates)
same = sum(x["identical_bytes"] == "True" for x in copies)
maximum = max(float(x["maxerr_p"]) for x in replay)
grid(
    "数据与模型",
    "对象|范围|核对量|结果",
    [
        ["原始字段", "重新构建校年", f"{count(raw, 'records'):,}项", f"差异为{count(raw, 'failures')}"],
        ["暂定版数据", "预警年度", f"{len(dates)}份", f"{late}份获取时间晚于预警日"],
        ["预测概率", f"{len(replay)}次拟合", f"{count(replay, 'n'):,}个", f"最大绝对差 {maximum:.10e}"],
        ["复现结果", "逐字节核对", f"{len(copies)}份", f"{same}份一致"],
        [
            "配对重抽",
            "四种设定与提升机",
            f"{boot['draws']:,}对",
            f"最大绝对差 {pv(boot['max_absolute_draw_difference'])}",
        ],
        [
            "得分区间",
            "同上",
            f"{boot['score_endpoints']}个端点",
            f"最大绝对差 {pv(boot['max_absolute_score_endpoint_difference'])}",
        ],
    ],
)
aud = load("audit_estimates")
mem = load("audit_memberships")
infl = load("influence_summary")
rows = []
for key, lbl in labels.items():
    a = [x for x in aud if x["id"] == key]
    b = [x for x in mem if x["id"] == key]
    assert len(a) == len(b) == 4 and all(x["n"] == x["equal_keys"] for x in b)
    f = next(x for x in infl if x["id"] == key)
    rows.append(
        [
            lbl,
            sum(int(x["checked"]) for x in a),
            pv(max(float(x["max_abs"]) for x in a)),
            str(sum(int(x["n"]) for x in b)),
            f["schools"],
            fl(f["max_in_SE"]),
        ]
    )
grid(
    "每项主分析及三项复核的计算差异与主分析删校偏移",
    "指标|核对数值|最大绝对差|核对校年数|删校次数|最大偏移",
    rows,
)
grid(
    "两项比例的 Fieller 区间反演核对",
    r"比例|设定|估计（\%）|95\%区间（\%）|最大 \(t\) 误差",
    [
        [
            ("少聘差占比" if x["id"] == "II1" else "全职分量占比"),
            specs[x["spec"]],
            fl(x["point"], 2),
            ci(x["lo"], x["hi"], 2),
            pv(x["max_t_error"]),
        ]
        for x in load("audit_ratios")
    ],
)
