"""Matched staff composition with an additive denominator decomposition."""

from _style import (
    result,
    FIG,
    TEAL,
    TEAL_LIGHT,
    ORANGE,
    ORANGE_LIGHT,
    PURPLE,
    GRAPHITE,
    MUTED,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    formal,
    spec_matrix,
    group_plot,
    group_legend,
    spec_plot,
    horizontal_ci,
    nlabel,
)
from matplotlib.lines import Line2D
import pandas as pd

paper_style()
results = pd.read_csv(result("paper_results.csv"))
parts = pd.read_csv(result("III_parts.csv"))
ratios = pd.read_csv(result("paper_ratios.csv")).query("id == 'III3'")
share, ft, non_track = [formal(results, i) for i in ["III2", "III3", "III4"]]
r = share.iloc[0]
specs = list(share.spec)
pt = parts.query("test == 'PT_component'").set_index("spec").loc[specs].reset_index()
ratio = ratios.set_index("spec").loc[specs].reset_index().rename(columns={"ratio": "estimate"})
fig, grid = figure(
    6.30,
    (1.14, 1),
    (1.14, 0.94, 0.98),
    left=0.182,
    right=0.953,
    top=0.917,
    bottom=0.091,
    wspace=0.64,
    hspace=0.91,
)

ax = fig.add_subplot(grid[0, 0])
panel(ax, "a", "兼职折算份额组差的分解", nlabel(r))
clean(ax, grid=None, categorical="y")
reference(ax, color=GRAPHITE)
ft0, pt0 = ft.iloc[0], pt.iloc[0]
ax.barh(2.87, ft0.estimate, height=0.30, color=TEAL_LIGHT, edgecolor=TEAL, lw=0.65)
ax.barh(
    2.87, pt0.estimate, height=0.30, left=ft0.estimate, color=ORANGE_LIGHT, edgecolor=ORANGE, lw=0.65
)
ax.text(ft0.estimate / 2, 2.87, "全职人数", ha="center", va="center", fontsize=6.7)
ax.text(ft0.estimate + pt0.estimate / 2, 2.87, "兼职", ha="center", va="center", fontsize=6.4)
for y, row, color, mark in [(2, r, GRAPHITE, "D"), (1, ft0, TEAL, "o"), (0, pt0, ORANGE, "s")]:
    horizontal_ci(ax, y, row.estimate, row.lo, row.hi, color, mark)
    ax.annotate(
        f"{row.estimate:+.2f}",
        (row.estimate, y),
        (0, 6),
        textcoords="offset points",
        ha="center",
        color=color,
        fontsize=6.7,
    )
ax.set_yticks([2, 1, 0], ["总组差", "全职分量", "兼职分量"])
ax.set_ylim(-0.45, 3.30)
ax.set_xlim(-0.47, 5.12)
ax.set_xticks([0, 1, 2, 3, 4, 5])
ax.set_xlabel("减员减对照 (百分点)")

ax = fig.add_subplot(grid[0, 1])
panel(ax, "b", "匹配两组的在岗构成变化", "兼职按 1/3 折算")
group_plot(
    ax, pd.concat([share.head(1), non_track.head(1)]), ["兼职折算\n份额变化", "非终身轨\n份额降幅"]
)
reference(ax, color=GRAPHITE)
ax.set_xlim(-3.05, 5.08)
ax.set_xticks([-2, 0, 2, 4])
ax.set_xlabel("相对基期变化 (百分点)")
group_legend(ax, ["匹配对照", "持续减员"], loc="lower right", fontsize=6.5, borderaxespad=0.2)

labels = ["主分析 · 1,384", "学生不降 · 1,054", "全部对照 · 4,246", "平衡学生增幅 · 1,373"]
axes = spec_matrix(
    fig,
    grid[1, :],
    [share, ft, pt, non_track],
    ["兼职折算份额", "全职分量", "兼职分量", "非终身轨降幅"],
    labels,
    (-0.60, 5.36),
    [0, 2, 4],
    "减员减对照 (百分点)",
    [TEAL, TEAL, ORANGE, PURPLE],
)
panel(axes[0], "c", "匹配规格复核（行内为校年数）")

ax = fig.add_subplot(grid[2, 0])
panel(ax, "d", "全职分量的两种替换顺序")
clean(ax, grid=None, categorical="y")
for field, color, mark, offset, filled in [
    ("FT_first", TEAL, "o", 0.12, True),
    ("FT_last", PURPLE, "s", -0.12, False),
]:
    rows = parts[parts.test.eq(field)].set_index("spec").loc[specs]
    for y, row in zip(range(3, -1, -1), rows.itertuples()):
        horizontal_ci(ax, y + offset, row.estimate, row.lo, row.hi, color, mark, filled, ms=3.65)
ax.set_yticks(range(3, -1, -1), [label.split(" · ")[0] for label in labels])
ax.set_ylim(-0.55, 3.50)
ax.set_xlim(2.32, 3.37)
ax.set_xticks([2.4, 2.7, 3, 3.3])
ax.set_xlabel("全职分量组差 (百分点)")
ax.legend(
    handles=[
        Line2D([], [], marker="o", color=TEAL, ls="", label="兼职固定为基期"),
        Line2D([], [], marker="s", color=PURPLE, ls="", mfc="white", label="兼职固定为后期"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.51, 1.005),
    ncol=2,
    borderaxespad=0,
    handletextpad=0.25,
    columnspacing=0.8,
    fontsize=6.4,
)

ax = fig.add_subplot(grid[2, 1])
r = ratio.iloc[0]
panel(
    ax,
    "e",
    "全职分量占总组差的比例",
    f"主分析 {r.estimate:.1f}% [{r.lo:.1f}, {r.hi:.1f}]；反演 95% 区间",
)
spec_plot(ax, ratio, [label.split(" · ")[0] for label in labels], counts=False, scale=(51, 109))
reference(ax, 100, color=GRAPHITE, ls=":")
ax.set_xticks([60, 70, 80, 90, 100])
ax.set_xlabel("全职分量 / 总组差 (%)")
fig.text(
    0.182, 0.024, "误差线为 95% 区间。使用全部对照时，在同年同类内重新加权。", fontsize=6.55, color=MUTED
)
save(fig, "fig5_staff_composition", outdir=FIG, dpi=600)
