"""Within-campus track differences and heterogeneity across institution types."""

from _style import (
    result,
    FIG,
    TEAL,
    ORANGE,
    BLUE,
    GRAPHITE,
    MUTED,
    paper_style,
    save,
    figure,
    panel,
    clean,
    formal,
    group_plot,
    spec_plot,
    horizontal_ci,
    reference,
    nlabel,
    effect,
)
from matplotlib.lines import Line2D
import pandas as pd

paper_style()
results = pd.read_csv(result("paper_results.csv"))
pairs = pd.read_csv(result("rq3_paired_rates.csv"))
own, doctoral, private = [formal(results, name) for name in ["II4", "IV1", "IV2"]]
r = own.iloc[0]
fig, grid = figure(
    5.65, (1.17, 1), (1.26, 1), left=0.14, right=0.916, top=0.918, bottom=0.115, wspace=0.53, hspace=0.64
)

ax = fig.add_subplot(grid[0, 0])
panel(ax, "a", "减员校年内的两轨新聘率", nlabel(r) + "；每点一校年")
clean(ax, grid="both")
ax.plot([0, 24], [0, 24], color=GRAPHITE, lw=0.8, ls="--", label="两轨同率")
ax.scatter(pairs.tenure_rate, pairs.non_tenure_rate, s=10, color=TEAL, alpha=0.56, ec="white", lw=0.24)
ax.errorbar(
    r.g0_estimate,
    r.g1_estimate,
    xerr=[[r.g0_estimate - r.g0_lo], [r.g0_hi - r.g0_estimate]],
    yerr=[[r.g1_estimate - r.g1_lo], [r.g1_hi - r.g1_estimate]],
    color=ORANGE,
    marker="D",
    ms=4.3,
    lw=1,
    capsize=2,
    label="两轨均值及 95% 区间",
    zorder=5,
)
ax.set_xlim(-0.7, 24)
ax.set_ylim(-2, 64)
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_yticks([0, 15, 30, 45, 60])
ax.set_xlabel("终身及在轨 (人 / 该轨基期百人 / 年)")
ax.set_ylabel("非终身轨 (人 / 该轨基期百人 / 年)")
ax.legend(loc="upper right", borderaxespad=0.35, handlelength=1.5)
ax.text(0.96, 0.70, f"配对差 {effect(r)}", fontsize=7.4, color=TEAL, ha="right", transform=ax.transAxes)

ax = fig.add_subplot(grid[0, 1])
panel(ax, "b", "同校配对差的复核", "非终身轨减终身及在轨，95% 区间")
spec_plot(ax, own, ["主分析", "前两年", "学生不降", "提高人数门槛"], scale=(0, 12.2))
ax.set_xticks([0, 3, 6, 9, 12])
ax.set_xlabel("人 / 各轨基期百人 / 年")

ax = fig.add_subplot(grid[1, 0])
panel(ax, "c", "院校类型的两轨率差", "组别估计及 95% 区间，左列为校年 / 学校")
group_plot(
    ax,
    pd.concat([doctoral.head(1), private.head(1)]),
    ["博士分类\n1,968 / 786", "公私属性\n1,972 / 787"],
    colors=(GRAPHITE, BLUE),
    spread=0.11,
)
ax.set_xlim(0, 17.2)
ax.set_xticks([0, 4, 8, 12, 16])
ax.set_xlabel("两轨新聘率差 (人 / 各轨基期百人 / 年)")
for y, row, labels in [
    (1, doctoral.iloc[0], ("其他已分类", "博士类")),
    (0, private.iloc[0], ("公立", "私立非营利")),
]:
    for est, dy, label, color in [
        (row.g0_estimate, 0.31, labels[0], GRAPHITE),
        (row.g1_estimate, -0.33, labels[1], BLUE),
    ]:
        ax.text(est, y + dy, label, ha="center", color=color, fontsize=6.6)

ax = fig.add_subplot(grid[1, 1])
panel(ax, "d", "分组与聚类口径复核")
clean(ax, grid="x", categorical="y")
reference(ax, color=GRAPHITE)
ax.set_xlim(-9.2, 7.1)
ax.set_xticks([-8, -4, 0, 4])
ax.set_ylim(-0.48, 3.54)
ax.set_yticks(range(3, -1, -1), ["主分析", "学生不降", "两轨各≥20", "替代口径¹"])
ax.set_xlabel("组差 (人 / 各轨基期百人 / 年)")
for rows, color, marker, offset in [
    (doctoral, BLUE, "o", 0.12),
    (private, ORANGE, "s", -0.12),
]:
    for y, row in zip(range(3, -1, -1), rows.itertuples()):
        horizontal_ci(
            ax, y + offset, row.estimate, row.lo, row.hi, color, marker, solid=row.spec == "main", ms=4.0
        )
ax.legend(
    handles=[
        Line2D([], [], ls="", marker="o", color=BLUE, label="博士类减其他"),
        Line2D([], [], ls="", marker="s", color=ORANGE, label="私立非营利减公立"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    borderaxespad=0,
    ncol=2,
    handletextpad=0.35,
    columnspacing=0.9,
    fontsize=6.3,
)
fig.text(
    0.47, 0.025, "¹ 博士类用早期卡内基分类；公私比较用州或特区聚类（50 簇）。", color=MUTED, fontsize=6.5
)
save(fig, "fig4_track_gaps", outdir=FIG, dpi=600)
