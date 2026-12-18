"""Adjusted hiring, contract gaps, and the headcount accounting identity."""

from _style import (
    result,
    FIG,
    TEAL,
    ORANGE,
    BLUE,
    GRAPHITE,
    MUTED,
    RULE,
    TEAL_LIGHT,
    ORANGE_LIGHT,
    paper_style,
    save,
    figure,
    panel,
    clean,
    formal,
    group_columns,
    group_plot,
    group_legend,
    spec_plot,
    spec_matrix,
    effect,
    horizontal_ci,
    reference,
    nlabel,
)
import pandas as pd

paper_style()
results = pd.read_csv(result("paper_results.csv"))
components = pd.read_csv(result("paper_hire_components.csv"))
account = pd.read_csv(result("paper_ratios.csv")).query("id == 'II1'")
all_hiring = [formal(results, i) for i in ["II1", "II2", "II3"]]
contract = formal(results, "II6")
fig, grid = figure(
    6.35,
    (1.21, 1),
    (1.03, 0.91, 1.03),
    left=0.19,
    right=0.955,
    top=0.913,
    bottom=0.094,
    wspace=0.65,
    hspace=0.82,
)
unit = "人 / 百名基期全职教师 / 年"
r = all_hiring[0].iloc[0]

ax = fig.add_subplot(grid[0, 0])
panel(ax, "a", "全职教师新聘规模", nlabel(r))
group_plot(ax, pd.concat([rows.head(1) for rows in all_hiring]), ["全职合计", "非终身轨", "终身及在轨"])
ax.set_xlim(0, 9.45)
ax.set_xticks([0, 2, 4, 6, 8])
ax.set_xlabel(f"年均新聘 ({unit})")
group_legend(
    ax,
    ["其他达标", "持续减员"],
    loc="lower right",
    fontsize=6.4,
    borderaxespad=0.2,
    bbox_to_anchor=(1, -0.02),
)

ax = fig.add_subplot(grid[0, 1])
panel(ax, "b", "非终身轨的合同分项", nlabel(r))
group_plot(
    ax, group_columns(components.query("spec == 'main'")), ["年度及更短", "其他合同"], spread=0.10
)
ax.set_xlim(0, 4.65)
ax.set_xticks(range(5))
ax.text(
    0.04,
    0.94,
    f"差中之差 {effect(contract.iloc[0])}",
    color=ORANGE,
    va="top",
    fontsize=6.6,
    transform=ax.transAxes,
)
ax.set_xlabel(f"年均新聘 ({unit})")

labels = ["主分析 · 2,140", "前两年 · 2,160", "学生不降 · 1,701", "人数门槛¹"]
order = ["main", "two_year", "strict", "large"]
frames = all_hiring + [contract.set_index("spec").loc[order].reset_index()]
axes = spec_matrix(
    fig,
    grid[1, :],
    frames,
    ["全职合计", "非终身轨", "终身及在轨", "合同差中之差"],
    labels,
    (-4, 0.30),
    [-4, -2, 0],
    f"减员减其他达标 ({unit})",
    [TEAL, TEAL, TEAL, ORANGE],
)
panel(axes[0], "c", "新聘组差的样本与窗口复核")
fig.text(
    0.19,
    0.027,
    "¹ 全职至少 100 人。前三项要求两轨各≥20（1,560 校年），合同检验各≥10（1,668 校年）。误差线为 95% 区间。",
    fontsize=6.55,
    color=MUTED,
)

r = account.loc[account.spec.eq("main")].iloc[0]
ax = fig.add_subplot(grid[2, 0])
panel(ax, "d", "年均净减员差的账目", nlabel(r) + "；正值表示减员组更多净减或少聘")
clean(ax, grid=None, categorical="y")
reference(ax, color=RULE)
ax.barh(2.82, r.shortfall_gap_estimate, height=0.27, color=TEAL_LIGHT, edgecolor=TEAL, lw=0.6)
ax.barh(
    2.82,
    r.residual_gap_estimate,
    left=r.shortfall_gap_estimate,
    height=0.27,
    color=ORANGE_LIGHT,
    edgecolor=ORANGE,
    lw=0.6,
)
ax.text(r.shortfall_gap_estimate / 2, 2.82, "少聘", ha="center", va="center", fontsize=6)
ax.text(
    r.shortfall_gap_estimate + r.residual_gap_estimate / 2,
    2.82,
    "其余净额",
    ha="center",
    va="center",
    fontsize=6,
)
for y, field, color, marker in [
    (2, "loss_gap", GRAPHITE, "D"),
    (1, "shortfall_gap", TEAL, "o"),
    (0, "residual_gap", ORANGE, "s"),
]:
    estimate, lo, hi = (r[f"{field}_{k}"] for k in ["estimate", "lo", "hi"])
    horizontal_ci(ax, y, estimate, lo, hi, color, marker, ms=4)
    ax.annotate(
        f"{estimate:.2f}",
        (estimate, y),
        (0, 6),
        textcoords="offset points",
        ha="center",
        fontsize=6.4,
        color=color,
    )
ax.set_ylim(-0.45, 3.22)
ax.set_xlim(0, 6.85)
ax.set_xticks([0, 2, 4, 6])
ax.set_yticks([2, 1, 0], ["净减员差", "少聘差", "其余净额"])
ax.set_xlabel(f"净减或少聘的组差 ({unit})")

ax = fig.add_subplot(grid[2, 1])
panel(
    ax,
    "e",
    "少聘差占净减员差的比例",
    f"主分析 {r.ratio_pct:.1f}% [{r.ratio_lo:.1f}, {r.ratio_hi:.1f}]；反演 95% 区间",
)
ratio = account.rename(columns={"ratio_pct": "estimate", "ratio_lo": "lo", "ratio_hi": "hi"})
spec_plot(
    ax,
    ratio,
    ["主分析", "前两年", "学生不降", "人数门槛¹"],
    counts=False,
    scale=(28, 64),
    colors=[BLUE] * 4,
)
ax.set_xticks([30, 40, 50, 60])
reference(ax, 50, color=GRAPHITE, ls=":")
ax.set_xlabel("少聘差 / 净减员差 (%)")
save(fig, "fig2_hiring_contracts", outdir=FIG, dpi=600)
