"""Partial regression and raw support of the contract composition association."""

from _style import (
    result,
    FIG,
    TEAL,
    TEAL_LIGHT,
    GRAPHITE,
    MUTED,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    formal,
    spec_plot,
    effect,
)
import numpy as np
import pandas as pd

paper_style()
data = pd.read_csv(result("rq3_contract_points.csv"))
rows = formal(pd.read_csv(result("paper_results.csv")), "II7")
r = rows.iloc[0]
fig, grid = figure(
    4.75,
    (1.36, 1),
    (1, 0.92),
    left=0.125,
    right=0.906,
    top=0.891,
    bottom=0.121,
    wspace=0.53,
    hspace=0.76,
)

ax = fig.add_subplot(grid[:, 0])
panel(ax, "a", "在岗与新聘合同构成的调整后关联", "n = 127 校年 / 100 校，每点一校年")
clean(ax, grid="both")
reference(ax)
reference(ax, axis="y")
x, y = data.baseline_resid_pp, data.hired_resid_pp
xx = np.linspace(x.min(), x.max(), 301)
bands = np.vstack([r.lo * xx / 10, r.hi * xx / 10])
ax.fill_between(xx, bands.min(axis=0), bands.max(axis=0), color=TEAL_LIGHT, linewidth=0)
ax.scatter(x, y, s=13, facecolor=TEAL, alpha=0.53, edgecolor="white", linewidth=0.28, zorder=4)
ax.plot(xx, r.estimate * xx / 10, color=TEAL, linewidth=1.45, zorder=5)
ax.text(0.04, 0.94, "基期占比每高 10 个百分点", fontsize=7.2, transform=ax.transAxes)
ax.text(0.04, 0.888, f"斜率 {effect(r)}", color=TEAL, weight="bold", fontsize=9, transform=ax.transAxes)
ax.text(0.04, 0.835, "阴影为斜率 95% 区间对应范围", color=MUTED, fontsize=6.55, transform=ax.transAxes)
ax.set_xlabel("基期在岗占比残差 (百分点)")
ax.set_ylabel("后续新聘占比残差 (百分点)")
ax.margins(x=0.075, y=0.095)

ax = fig.add_subplot(grid[0, 1])
panel(ax, "b", "学生、师资与新聘门槛复核", "斜率及 95% 区间")
spec_plot(ax, rows, ["主分析", "学生不降", "较大院校", "新聘≥20"], scale=(0, 10))
ax.set_xticks([0, 2, 4, 6, 8, 10])
ax.set_xlabel("新聘占比差 (百分点 / 基期每增 10 点)")

ax = fig.add_subplot(grid[1, 1])
panel(ax, "c", "原始合同占比", "短期含年度及更短，气泡面积与校年数成正比")
clean(ax, grid="both")
ax.plot([0, 100], [0, 100], ls="--", color=GRAPHITE, lw=0.8)
raw = (
    data.groupby(["baseline_pct", "hired_pct"])
    .size()
    .rename("count")
    .reset_index()
    .sort_values("count", ascending=False)
)
ax.scatter(
    raw.baseline_pct,
    raw.hired_pct,
    s=4.4 * raw["count"],
    facecolor=TEAL,
    alpha=0.49,
    linewidth=0.30,
    edgecolor="white",
    clip_on=False,
)
largest = raw.iloc[0]
ax.annotate(
    f"{int(largest['count'])} 校年",
    (largest.baseline_pct, largest.hired_pct),
    xytext=(72, 109),
    textcoords="data",
    ha="right",
    va="center",
    color=MUTED,
    fontsize=6.6,
    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": GRAPHITE, "shrinkB": 6},
)
ax.set_xlim(-4, 109)
ax.set_ylim(-5, 115)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("基期在岗短期合同占比 (%)")
ax.set_ylabel("后续新聘短期合同占比 (%)", labelpad=2)
save(fig, "fig3_contract_persistence", outdir=FIG, dpi=600)
