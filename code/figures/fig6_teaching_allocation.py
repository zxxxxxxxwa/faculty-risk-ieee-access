"""Effects on the official student-staff ratio and annual credit load per staff FTE."""

from _style import (
    result,
    FIG,
    TEAL,
    BLUE,
    ORANGE,
    GRAPHITE,
    PALE,
    MUTED,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    horizontal_ci,
    formal,
    spec_plot,
    nlabel,
    effect,
    nfmt,
)
import numpy as np
import pandas as pd

paper_style()
results = pd.read_csv(result("paper_results.csv"))
fig, grid = figure(
    4.88,
    (1, 1.08),
    (1, 1.18),
    left=0.169,
    right=0.940,
    top=0.891,
    bottom=0.135,
    wspace=0.76,
    hspace=0.69,
)
setup = [
    ("III1", "官方生师比", (-0.12, 1.25), [0, 0.5, 1.0], 0.5, TEAL),
    ("III5", "全年注册学分 / 折算教学人员", (-0.9, 15), [0, 3, 6, 9, 12, 15], 3, BLUE),
]


def outcome_axis_label(ax, id):
    if id == "III1":
        ax.set_xlabel("变化 (折算学生 / 折算教学人员)")
    else:
        ax.set_xlabel("相对基期变化 (对数点)")


for i, (id, title, xlim, ticks, threshold, color) in enumerate(setup):
    rows = formal(results, id)
    r = rows.iloc[0]
    ax = fig.add_subplot(grid[0, i])
    panel(ax, "ab"[i], title, nlabel(r) + "；95% 区间")
    clean(ax, categorical="y")
    reference(ax, ls=":")
    ax.axhspan(-0.34, 0.34, color=PALE, zorder=0)
    for y, prefix, col, marker in [
        (2, "g0_", GRAPHITE, "s"),
        (1, "g1_", color, "o"),
        (0, "", color, "D"),
    ]:
        horizontal_ci(
            ax,
            y,
            r[prefix + "estimate"],
            r[prefix + "lo"],
            r[prefix + "hi"],
            col,
            marker,
            y != 2,
            ms=4.6,
        )
    ax.set_yticks([2, 1, 0], [f"匹配对照 · {nfmt(r.n0)}", f"持续减员 · {nfmt(r.n1)}", "减员减对照"])
    ax.set_ylim(-0.5, 2.67)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    outcome_axis_label(ax, id)
    label = f"组差 {effect(r)}"
    if i == 1:
        transformed = 100 * np.expm1(r[["estimate", "lo", "hi"]].astype(float).to_numpy() / 100)
        foot = f"学分几何增长倍数差 {transformed[0]:+.2f}% [{transformed[1]:.2f}, {transformed[2]:.2f}]"
    ax.text(
        0.97,
        0.957,
        label,
        ha="right",
        va="top",
        color=color,
        transform=ax.transAxes,
        fontsize=6.7,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.55),
    )

    ax = fig.add_subplot(grid[1, i])
    panel(ax, "cd"[i], "生师比的匹配复核" if i == 0 else "学分指标的匹配复核", "组差及 95% 区间")
    spec_plot(ax, rows, scale=xlim, colors=[color] * len(rows))
    reference(ax, threshold, color=ORANGE, ls=(0, (5, 2)))
    ax.set_xticks(ticks)
    outcome_axis_label(ax, id)
fig.text(0.167, 0.041, "虚线标方案关注量（生师比 0.5，学分 3 对数点）。", color=MUTED, fontsize=6.65)
fig.text(0.583, 0.041, foot, color=MUTED, fontsize=6.65, ha="left")
save(fig, "fig6_teaching_allocation", outdir=FIG, dpi=600)
