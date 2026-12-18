"""Discrimination and calibration of the locked DTRF on temporally held-out records."""

from _style import (
    result,
    SUPP,
    TEAL,
    BLUE,
    ORANGE,
    GRAPHITE,
    MUTED,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    vertical_ci,
    nfmt,
)
import numpy as np
import pandas as pd

paper_style()
pr = pd.read_csv(result("rq1_precision_recall.csv")).iloc[:-1]
cal = pd.read_csv(result("rq1_calibration.csv"))
ranking = pd.read_csv(result("rq1_ranking.csv")).set_index("metric")
stats = pd.read_csv(result("rq1_dtrf_period.csv"))
overall = stats.query("period == 'pool'").iloc[0]
annual = stats.query("period != 'pool'").reset_index(drop=True)
fig, grid = figure(
    5.3, (1.18, 1), (1.28, 1), left=0.118, right=0.965, top=0.909, bottom=0.13, wspace=0.37, hspace=0.64
)

ax = fig.add_subplot(grid[0, 0])
panel(
    ax,
    "a",
    "双阈值联合风险森林的时间留出排序",
    "4,536 个校年，1,203 所学校，174 次事件；方括号为 95% 区间",
)
clean(ax, grid="y")
recall = 100 * pr.recall.iloc[::-1]
precision = 100 * pr.precision.iloc[::-1]
ax.step(recall, precision, where="pre", color=TEAL, lw=1.25)
reference(ax, 100 * overall.prevalence, axis="y", color=GRAPHITE)
ax.set_xlim(5, 100.6)
ax.set_ylim(0, 17.5)
ax.set_xticks([5, 25, 50, 75, 100])
ax.set_yticks([0, 4, 8, 12, 16])
ax.set_xlabel("召回率 (%)")
ax.set_ylabel("精确率 (%)")
ap, area = ranking.loc["AP"], ranking.loc["ROC AUC"]
ax.text(
    0.04,
    0.94,
    f"平均精确率 {100 * ap.estimate:.2f}% [{100 * ap.lo:.2f}, {100 * ap.hi:.2f}]",
    transform=ax.transAxes,
    va="top",
    fontsize=7.4,
    color=TEAL,
    weight="bold",
)
ax.text(
    0.04,
    0.825,
    f"受试者工作特征曲线下面积\n{area.estimate:.3f} [{area.lo:.3f}, {area.hi:.3f}]",
    transform=ax.transAxes,
    va="top",
    fontsize=7.1,
)
ax.text(
    0.975,
    0.125,
    f"事件率参照 {100 * overall.prevalence:.2f}%",
    ha="right",
    transform=ax.transAxes,
    fontsize=6.5,
    color=MUTED,
)
inset = ax.inset_axes([0.65, 0.49, 0.33, 0.43])
clean(inset, grid=None)
inset.step(recall, precision, where="pre", color=TEAL, lw=0.8)
reference(inset, 100 * overall.prevalence, axis="y", color=GRAPHITE)
inset.set_xlim(-2.2, 100.7)
inset.set_ylim(0, 105)
inset.set_xticks([0, 50, 100])
inset.set_yticks([0, 100])
inset.tick_params(labelsize=5.7, pad=2)
inset.text(
    0.95, 0.88, "全召回域", transform=inset.transAxes, ha="right", va="top", fontsize=5.9, color=MUTED
)

ax = fig.add_subplot(grid[0, 1])
panel(ax, "b", "双阈值联合风险森林的分组校准", "每箱 453–454 校年，95% 区间")
clean(ax, grid="both")
ax.plot([0, 11], [0, 11], ls="--", color=GRAPHITE, lw=0.75, label="预测与观察一致")
ax.legend(loc="upper left", borderaxespad=0.4, handlelength=1.4)
ax.plot(100 * cal.mean_p, 100 * cal.observed, color=TEAL, lw=0.8, alpha=0.75)
for row in cal.itertuples():
    vertical_ci(ax, 100 * row.mean_p, 100 * row.observed, 100 * row.lo, 100 * row.hi, color=TEAL, ms=3.5)
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 10.5)
ax.set_xticks([0, 2, 4, 6, 8, 10])
ax.set_yticks([0, 2, 4, 6, 8, 10])
ax.set_xlabel("平均预测概率 (%)")
ax.set_ylabel("观察发生率 (%)")

bottom = grid[1, :].subgridspec(1, 2, wspace=0.37, width_ratios=[1.18, 1])
ax = fig.add_subplot(bottom[0, 0])
ax2 = fig.add_subplot(bottom[0, 1])
panel(ax, "c", "各基准年概率误差与事件率", "点和误差线为估计及校级重抽 95% 区间")
for slot, label, key, col, marker in [
    (ax, "布里尔分数 (×100)", "brier", BLUE, "o"),
    (ax2, "事件发生率 (%)", "prevalence", ORANGE, "s"),
]:
    clean(slot, grid="y")
    slot.set_ylim(1.5, 6.8)
    slot.set_yticks([2, 3, 4, 5, 6])
    xs = np.arange(len(annual))
    slot.plot(xs, annual[key] * 100, color=col, lw=1)
    for j, row in enumerate(annual.itertuples()):
        vertical_ci(
            slot,
            j,
            100 * getattr(row, key),
            100 * getattr(row, key + "_lo"),
            100 * getattr(row, key + "_hi"),
            color=col,
            marker=marker,
        )
    slot.set_xlim(-0.22, 3.22)
    slot.set_xticks(xs, [f"{r.period}\n{nfmt(r.n)}/{int(r.events)}" for r in annual.itertuples()])
    slot.set_xlabel("基准年（校年 / 事件）")
    slot.set_ylabel(label)
save(fig, "figS1_temporal_diagnostics", outdir=SUPP, dpi=600)
