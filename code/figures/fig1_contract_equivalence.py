"""Paired contract effects, an equivalence region, and retraining stability."""

from _style import (
    result,
    FIG,
    TEAL,
    ORANGE,
    PURPLE,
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
brier = pd.read_csv(result("inference.csv"))
annual = pd.read_csv(result("annual_and_ebm.csv"))
scores = pd.read_csv(result("I_scores.csv"))
refits = pd.read_csv(result("refit_replicates.csv"))

fig, grid = figure(
    5.58, (1.1, 1), (1.16, 1), left=0.157, right=0.902, top=0.897, bottom=0.155, wspace=0.42, hspace=0.86
)
brier = brier.assign(
    improve_pct=brier.R_pct,
    lo=100 * brier.boot_R_lo95,
    hi=100 * brier.boot_R_hi95,
    lo90=100 * brier.score_R_lo90,
    hi90=100 * brier.score_R_hi90,
)
log = scores.query("loss == 'log' and period == 'pool'")
specs = ["main", "merged", "enrollment100", "faculty100"]
labels = ["主分析", "合并合同类别", "学生人数不降", "全职至少 100 人"]
for i, (frame, title, color) in enumerate(
    [(brier, "布里尔分数（主评分）", TEAL), (log, "对数损失复核", ORANGE)]
):
    ax = fig.add_subplot(grid[0, i])
    rows = frame.set_index("scenario").loc[specs]
    count = rows.iloc[0]
    sub = (
        f"n = {nfmt(count.n)} 校年 / {nfmt(count.schools)} 校 / {int(count.events)} 事件"
        if i == 0
        else "沿用同一批冻结预测"
    )
    panel(ax, "ab"[i], title, sub)
    ax.axvspan(-1, 1, color=TEAL_LIGHT, alpha=0.75, zorder=0)
    ax.axhspan(2.66, 3.34, color="white", alpha=0.68, zorder=0.4)
    reference(ax, color=GRAPHITE)
    for limit in [-1, 1]:
        reference(ax, limit, color=TEAL, ls="-")
    for limit in [-0.5, 0.5]:
        reference(ax, limit, color=GRAPHITE, ls=":")
    for y, r in zip(range(3, -1, -1), rows.itertuples()):
        ax.hlines(y, r.lo, r.hi, color=color, lw=1, zorder=2)
        ax.hlines(y, r.lo90, r.hi90, color=color, lw=2.75, zorder=3)
        ax.plot(
            r.improve_pct,
            y,
            marker="o" if y == 3 else "D",
            ls="",
            color=color,
            mfc=color if y == 3 else "white",
            ms=4.4,
            zorder=4,
        )
        if i == 1:
            ax.text(
                1.02,
                y,
                f"{nfmt(r.n)} / {int(r.events)}",
                va="center",
                fontsize=6.25,
                color=MUTED,
                transform=ax.get_yaxis_transform(),
            )
    if i == 1:
        ax.text(1.005, 1.015, "校年 / 事件", transform=ax.transAxes, fontsize=6, color=MUTED)
    clean(ax, grid=None, categorical="y")
    ax.set_yticks(range(3, -1, -1), labels if i == 0 else [""] * 4)
    ax.set_ylim(-0.62, 3.56)
    ax.set_xlim(-1.12, 1.12)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("相对误差改善 (%)")

fig.legend(
    handles=[
        Line2D([], [], color=GRAPHITE, lw=1, label="95% 区间"),
        Line2D([], [], color=GRAPHITE, lw=2.75, label="反演 90% 区间"),
        Line2D([], [], color=TEAL, lw=0.75, label="±1% 预设等效界"),
        Line2D([], [], color=GRAPHITE, lw=0.75, ls=":", label="±0.5% 较严界"),
    ],
    loc="center",
    bbox_to_anchor=(0.526, 0.531),
    ncol=4,
    handlelength=1.25,
    columnspacing=1.2,
    handletextpad=0.5,
)

ax = fig.add_subplot(grid[1, 0])
panel(ax, "c", "主规格的逐年配对改善", "同一基准年内比较有无合同细项")
clean(ax, grid="y")
reference(ax, axis="y", color=GRAPHITE)
years = list(range(2018, 2022))
select = list(map(str, years))
annual_brier = annual.query("scenario == 'main'").set_index("period").loc[select]
annual_log = scores.query("scenario == 'main' and loss == 'log'").set_index("period").loc[select]
for data, fields, mult, color, marker, offset, ls, label in [
    (
        annual_brier,
        ["R_pct", "boot_R_lo95", "boot_R_hi95"],
        100,
        TEAL,
        "o",
        -0.075,
        "-",
        "布里尔分数 （平方损失）",
    ),
    (annual_log, ["improve_pct", "lo", "hi"], 1, ORANGE, "s", 0.075, "--", "对数损失"),
]:
    xs = np.asarray(years) + offset
    ax.plot(xs, data[fields[0]], color=color, lw=0.95, ls=ls, marker=marker, ms=3, label=label)
    for x, (est, lo, hi) in zip(xs, data[fields].to_numpy()):
        vertical_ci(ax, x, est, lo * mult, hi * mult, color, marker, ms=3.7)
ax.legend(loc="upper left", ncol=2, borderaxespad=0.35, handlelength=1.3)
ax.set_ylim(-0.70, 1.11)
ax.set_xlim(2017.68, 2021.32)
ax.set_yticks([-0.5, 0, 0.5, 1])
ax.set_xticks(
    years, [f"{y}\n{nfmt(n)} / {e}" for y, n, e in zip(years, annual_brier.n, annual_brier.events)]
)
ax.set_xlabel("基准年（校年 / 事件）")
ax.set_ylabel("相对误差改善 (%)")

ax = fig.add_subplot(grid[1, 1])
panel(ax, "d", "重训后的布里尔分数相对改善", "每次重训汇总全部可评分校年")
clean(ax, grid="y")
reference(ax, color=GRAPHITE)
for kind, label, color, ls in [("panel", "整校重抽", TEAL, "-"), ("seed", "更换种子", PURPLE, "--")]:
    values = np.sort(100 * refits.loc[refits.type.eq(kind), "R"].to_numpy())
    cumulative = np.arange(len(values) + 1) / len(values) * 100
    ax.step(
        np.r_[-0.28, values, 0.20],
        np.r_[cumulative, 100],
        where="post",
        lw=1.2,
        color=color,
        ls=ls,
        label=f"{label}（{len(values)} 次）",
    )
    if kind == "seed":
        ax.plot(values, cumulative[1:], ls="", marker="s", color=color, mfc="white", ms=2.9)
ax.set_xlim(-0.28, 0.20)
ax.set_ylim(0, 104)
ax.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("布里尔分数相对改善 (%)")
ax.set_ylabel("累积重训比例 (%)")
ax.legend(loc="upper left", handlelength=1.45, borderaxespad=0.45)
strict_rule = log.loc[log.scenario.eq("faculty100"), "equiv_05"].iloc[0]
fig.text(
    0.157,
    0.031,
    f"全职至少 100 人时，对数损失在 ±0.5% 界的等效检验 p = {strict_rule:.4f}。",
    color=MUTED,
    fontsize=6.65,
)
save(fig, "fig1_contract_equivalence", outdir=FIG, dpi=600)
