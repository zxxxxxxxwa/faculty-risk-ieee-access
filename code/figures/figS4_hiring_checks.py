"""Exploratory changes versus baseline and component contract sensitivities."""

from _style import (
    result,
    SUPP,
    TEAL,
    ORANGE,
    MUTED,
    GRAPHITE,
    paper_style,
    save,
    figure,
    panel,
    group_plot,
    group_legend,
    formal,
    spec_plot,
    spec_matrix,
    reference,
    nfmt,
)
import pandas as pd

paper_style()
results = pd.read_csv(result("paper_results.csv"))
components = pd.read_csv(result("paper_hire_components.csv"))
change = formal(results, "II5")
labels = ["主分析", "学生人数不降", "学生增幅封顶", "两期作基准"]
fig, grid = figure(
    4.66,
    (1.11, 1),
    (1.14, 0.9),
    left=0.175,
    right=0.93,
    top=0.89,
    bottom=0.118,
    wspace=0.69,
    hspace=0.77,
)
ax = fig.add_subplot(grid[0, 0])
main = change.iloc[0]
panel(ax, "a", "新聘相对本校基期的变化", f"{nfmt(main.n)} 个校年，{nfmt(main.schools)} 所学校")
group_plot(ax, change, labels, spread=0.135)
reference(ax, color=GRAPHITE)
ax.set_xlim(-1.95, 2.31)
ax.set_xticks([-1, 0, 1, 2])
ax.set_ylim(-0.55, 4.00)
ax.set_xlabel("新聘差 (人 / 百名基期全职教师 / 年)")
group_legend(ax, ["其他达标", "持续减员"], loc="upper left", bbox_to_anchor=(0.02, 1.016), fontsize=6.2)

ax = fig.add_subplot(grid[0, 1])
panel(ax, "b", "新聘变化的组间对比", "点线为估计与 95% 区间")
spec_plot(ax, change, labels, scale=(-3.18, 0.28), colors=[TEAL] * 4)
ax.set_xticks([-3, -2, -1, 0])
ax.set_xlabel("减员减其他达标 (人 / 基期全职百人 / 年)")

order = ["main", "two_year", "strict", "large"]
frames = [
    components.query("component == @c").set_index("spec").loc[order].reset_index()
    for c in ["AL", "other"]
]
axes = spec_matrix(
    fig,
    grid[1, :],
    frames,
    ["年度及更短合同", "其他合同"],
    ["主分析 · 2,140", "前两年 · 2,160", "学生不降 · 1,701", "较大院校 · 1,668"],
    (-2.48, 0.24),
    [-2, -1, 0],
    "减员减其他达标 (人 / 百名基期全职教师 / 年)",
    [TEAL, ORANGE],
)
panel(axes[0], "c", "非终身轨合同分项的组差复核")
fig.text(
    0.175,
    0.026,
    "c 的行内数字为校年数。较大院校为全职至少 100 人且两轨各至少 10 人。",
    fontsize=6.5,
    color=MUTED,
)
save(fig, "figS4_hiring_checks", outdir=SUPP, dpi=600)
