"""Yearly paired score sensitivity and alternate predictor fit settings."""

from _style import (
    result,
    SUPP,
    TEAL,
    ORANGE,
    TEAL_LIGHT,
    PURPLE,
    GRAPHITE,
    MUTED,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    vertical_ci,
    spec_plot,
)
import pandas as pd

paper_style()
brier = pd.read_csv(result("annual_and_ebm.csv"))
log = pd.read_csv(result("I_scores.csv")).query("loss == 'log'")
candidates = pd.read_csv(result("candidate_count_check.csv"))
fig, grid = figure(
    6.20, (1.15, 1), (1.7, 1), left=0.15, right=0.939, top=0.909, bottom=0.101, wspace=0.54, hspace=0.59
)
upper = grid[0, :].subgridspec(2, 4, wspace=0.18, hspace=0.17)
specs = ["main", "merged", "enrollment100", "faculty100"]
titles = ["主分析", "合并合同", "学生人数不降", "全职至少 100 人"]
years = ["2018", "2019", "2020", "2021"]
for i, (data, color, score, est, lo, hi, mult, marker) in enumerate(
    [
        (brier, TEAL, "布里尔分数", "R_pct", "boot_R_lo95", "boot_R_hi95", 100, "o"),
        (log, ORANGE, "对数损失", "improve_pct", "lo", "hi", 1, "s"),
    ]
):
    for j, (spec, title) in enumerate(zip(specs, titles)):
        ax = fig.add_subplot(upper[i, j])
        if i == j == 0:
            panel(ax, "a", "合同信息的逐年配对改善")
        if not i:
            ax.text(0.5, 1.016, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=7)
        if not j:
            ax.set_ylabel(f"{score} 相对改善 (%)")
        else:
            ax.tick_params(labelleft=False)
        ax.axhspan(-1, 1, color=TEAL_LIGHT, alpha=0.65, zorder=0)
        for value in (-1, 0, 1):
            reference(ax, value, axis="y", color=GRAPHITE, ls="--" if value else "-")
        rows = data[data.scenario.eq(spec)].set_index("period").loc[years]
        ax.plot(range(4), rows[est], color=color, lw=0.8, ls="-" if not i else "--")
        for k, (effect, lower, upper_bound) in enumerate(rows[[est, lo, hi]].to_numpy()):
            vertical_ci(ax, k, effect, mult * lower, mult * upper_bound, color, marker, ms=3)
        ax.set_xlim(-0.36, 3.36)
        ax.set_ylim(-1.70, 1.60)
        ax.set_yticks([-1, 0, 1])
        ax.set_xticks(range(4), years if i else [])
        if i and j == 1:
            ax.set_xlabel("基准年")
            ax.xaxis.set_label_coords(1.10, -0.15)
        clean(ax, None)

ax = fig.add_subplot(grid[1, 0])
panel(ax, "b", "候选数与替代模型复核", "4,536 个校年，1,203 所学校，174 次事件")
alternatives = pd.concat([candidates, brier.query("scenario == 'EBM' and period == 'pool'")])
alternatives = alternatives.assign(
    spec=["main", "six", "seven", "EBM"],
    estimate=alternatives.R_pct,
    lo=100 * alternatives.boot_R_lo95,
    hi=100 * alternatives.boot_R_hi95,
)
spec_plot(
    ax,
    alternatives,
    ["候选数 6 / 7", "候选数 6 / 6", "候选数 7 / 7", "可解释提升机内配对"],
    scale=(-0.16, 0.25),
    colors=[TEAL, TEAL, TEAL, PURPLE],
    counts=False,
)
ax.set_xticks([-0.1, 0, 0.1, 0.2])
ax.set_xlabel("布里尔分数相对改善 (%)")

ax = fig.add_subplot(grid[1, 1])
panel(ax, "c", "依次删除单个基准年", "点线为按校配对重抽 95% 区间")
omit = brier.loc[brier.scenario.eq("main") & brier.period.str.startswith("omit_")].sort_values("period")
omit = omit.assign(
    spec=omit.period, estimate=omit.R_pct, lo=100 * omit.boot_R_lo95, hi=100 * omit.boot_R_hi95
)
spec_plot(ax, omit, [f"剔除 {year[-4:]}" for year in omit.period], scale=(-0.16, 0.25))
ax.set_xticks([-0.1, 0, 0.1, 0.2])
ax.set_xlabel("布里尔分数相对改善 (%)")
fig.text(
    0.15,
    0.026,
    "a 的误差线为 95% 区间，阴影标 ±1% 合并等效界。b 的候选数依次为无合同臂、有合同臂。",
    fontsize=6.5,
    color=MUTED,
)
save(fig, "figS2_score_sensitivity", outdir=SUPP, dpi=600)
