"""Follow-up shifts and covariate balance for the three main matched populations."""

from _style import (
    result,
    SUPP,
    TEAL,
    BLUE,
    PURPLE,
    ORANGE,
    GRAPHITE,
    MUTED,
    TEAL_LIGHT,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    vertical_ci,
    nfmt,
)
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

paper_style()
events = pd.read_csv(result("III_event_paths.csv"))
credits = pd.read_csv(result("IIIc_paths.csv"))
balance = pd.concat([pd.read_csv(result("III_balance.csv")), pd.read_csv(result("IIIc_balance.csv"))])
results = pd.read_csv(result("paper_results.csv")).query("role == 'main'").set_index("id")
fig, grid = figure(
    5.1,
    (1, 1, 1.08),
    (1.06, 1),
    left=0.15,
    right=0.972,
    top=0.901,
    bottom=0.117,
    wspace=0.39,
    hspace=0.65,
)
columns = [
    ("III2", "pt_share", "兼职折算份额", "组差 (百分点)", TEAL, events),
    ("III1", "ratio", "官方生师比", "组差 (折算学生 / 折算人员)", BLUE, events),
    ("III5", "credit_per_staff", "折算教学人员对应学分", "组差 (对数点)", PURPLE, credits),
]
covariates = {
    "logF": "全职师资规模",
    "logS": "全日制学生规模",
    "fracN": "非终身轨占比",
    "gF": "近期师资变动",
    "gS": "近期入学变动",
    "stateS": "生均州拨款",
}
for i, (id, name, title, unit, color, source) in enumerate(columns):
    r = results.loc[id]
    ax = fig.add_subplot(grid[0, i])
    panel(ax, "abc"[i], title, f"{nfmt(r.n)} 个校年，{nfmt(r.schools)} 所学校")
    obs = source[(source.test == name) & source.spec.eq("main") & source.h.isin([1, 2, 3])].sort_values(
        "h"
    )
    assert len(obs) == 3 and obs.n.eq(r.n).all() and not obs.partial.any()
    np.testing.assert_allclose(obs[obs.h.isin([2, 3])].estimate.mean(), r.estimate, atol=1e-10)
    ax.axvspan(1.55, 3.33, color=TEAL_LIGHT, alpha=0.65)
    clean(ax, grid="y")
    reference(ax, axis="y")
    ax.plot(obs.h, obs.estimate, color=color, lw=1.05)
    for row in obs.itertuples():
        vertical_ci(ax, row.h, row.estimate, row.lo, row.hi, color, "o", ms=4)
    ax.set_xlim(0.69, 3.31)
    ax.set_xticks([1, 2, 3], ["+1", "+2", "+3"])
    ax.set_xlabel("距基期 (年)")
    ax.set_ylabel(unit)
    ax.margins(y=0.18)

    ax = fig.add_subplot(grid[1, i])
    panel(ax, "def"[i], ["兼职份额的匹配平衡", "生师比的匹配平衡", "学分指标的匹配平衡"][i])
    values = (
        balance.query("outcome == @name and spec == 'main'").set_index("variable").loc[list(covariates)]
    )
    clean(ax, categorical="y")
    reference(ax, 0.1, color=GRAPHITE)
    yy = np.arange(len(values))[::-1]
    for metric, c, mark, offset, fill in [
        ("smd_before", GRAPHITE, "s", 0.16, "white"),
        ("smd_initial", ORANGE, "D", 0.0, ORANGE),
        ("smd_final", TEAL, "o", -0.16, TEAL),
    ]:
        ax.plot(
            np.abs(values[metric]), yy + offset, ls="", marker=mark, ms=3.6, color=c, mfc=fill, mew=0.8
        )
    ax.set_yticks(yy, list(covariates.values()) if i == 0 else [""] * len(covariates))
    ax.set_ylim(-0.49, len(yy) - 0.46)
    ax.set_xlim(-0.035, 0.65)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("绝对标准化差")
fig.text(0.15, 0.505, "误差线为 95% 区间，阴影标第 2、3 年主估计窗口。", color=MUTED, fontsize=6.6)
fig.legend(
    handles=[
        Line2D([], [], ls="", marker="s", color=GRAPHITE, mfc="white", ms=3.8, label="匹配前"),
        Line2D([], [], ls="", marker="D", color=ORANGE, ms=3.8, label="初步匹配"),
        Line2D([], [], ls="", marker="o", color=TEAL, ms=3.8, label="重加权后"),
        Line2D([], [], ls="--", color=GRAPHITE, lw=0.7, label="0.1 参考线"),
    ],
    ncol=4,
    loc="center",
    bbox_to_anchor=(0.56, 0.038),
    handlelength=1,
    handletextpad=0.4,
    columnspacing=1.3,
)
save(fig, "figS3_matching_diagnostics", outdir=SUPP, dpi=600)
