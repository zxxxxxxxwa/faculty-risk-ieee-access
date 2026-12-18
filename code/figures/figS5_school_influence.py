"""Fixed-cohort leave-one-school influence across published outcomes."""

from _style import (
    result,
    SUPP,
    TEAL,
    GRAPHITE,
    PURPLE,
    ORANGE,
    MUTED,
    PALE,
    TEAL_LIGHT,
    paper_style,
    save,
    figure,
    panel,
    clean,
    reference,
    nfmt,
)
import numpy as np
import pandas as pd

paper_style()
full = pd.read_csv(result("influence_summary.csv")).set_index("id")
cases = pd.read_csv(result("influence_values.csv"))
cases["shift"] = cases.change / cases.id.map(full.full_se)
recruit = {
    "II1": "全职新聘",
    "II2": "非终身轨新聘",
    "II3": "终身及在轨新聘",
    "II4": "校内两轨率差",
    "II5": "相对基期新聘变化",
    "II6": "短合同差中之差",
    "II7": "合同构成斜率",
    "IV1": "博士类院校差",
    "IV2": "私立非营利差",
}
staffing = {
    "III1": "官方生师比",
    "III2": "兼职折算份额",
    "III3": "全职人数分量",
    "III4": "非终身轨降幅",
    "III5": "折算人员对应学分",
}
limits = (-0.67, 0.67)
ticks = [-0.6, -0.3, 0, 0.3, 0.6]
unit = "估计偏移 (全样本标准误)"
fig, grid = figure(
    4.58,
    (0.99, 1.03),
    (0.84, 1.13),
    left=0.16,
    right=0.929,
    top=0.88,
    bottom=0.15,
    wspace=0.77,
    hspace=0.73,
)
ax = fig.add_subplot(grid[0, 0])
values = np.sort(cases.query("id == 'I1'")["shift"].to_numpy())
panel(ax, "a", "合同细项对数损失的删校影响", f"共 {nfmt(len(values))} 次逐校删除")
clean(ax, grid=None)
reference(ax, color=GRAPHITE)
central = np.quantile(values, [0.025, 0.975])
ax.axvspan(*central, color=TEAL_LIGHT, zorder=0)
ax.step(
    np.r_[limits[0], values, limits[1]],
    np.r_[0, np.arange(1, len(values) + 1) / len(values) * 100, 100],
    where="post",
    color=TEAL,
    lw=1.35,
)
ax.plot(central, [2.5, 97.5], marker="o", ms=3.2, ls="", mfc="white", mec=TEAL)
ax.set_xlim(-0.064, 0.064)
ax.set_xticks([-0.06, -0.03, 0, 0.03, 0.06])
ax.set_ylim(0, 105)
ax.set_yticks([0, 50, 100])
ax.set_xlabel(unit)
ax.set_ylabel("累积删校比例 (%)")

for slot, key, title, names, color in [
    (grid[:, 1], "b", "新聘与院校类型", recruit, PURPLE),
    (grid[1, 0], "c", "匹配后人员与教学资源", staffing, ORANGE),
]:
    ax = fig.add_subplot(slot)
    panel(ax, key, title, "中位数、中央 95% 经验范围及全范围")
    clean(ax, grid=None, categorical="y")
    reference(ax, color=GRAPHITE)
    ys = list(range(len(names) - 1, -1, -1))
    for y, id in zip(ys, names):
        if y % 2 == 0:
            ax.axhspan(y - 0.38, y + 0.38, color=PALE, zorder=0)
        obs = cases.loc[cases.id.eq(id), "shift"]
        lo, middle, hi = obs.quantile([0.025, 0.5, 0.975])
        ax.hlines(y, obs.min(), obs.max(), color=MUTED, lw=0.9, zorder=2)
        ax.plot([obs.min(), obs.max()], [y, y], marker="|", ls="", color=MUTED, ms=4)
        ax.hlines(y, lo, hi, color=color, lw=2.8, zorder=3)
        ax.plot(middle, y, marker="D", mfc="white", mec=color, ms=3.6, zorder=4)
        ax.text(
            1.025,
            y,
            nfmt(len(obs)),
            va="center",
            color=MUTED,
            fontsize=6.4,
            transform=ax.get_yaxis_transform(),
        )
    ax.text(1.025, 1.02, "删校次数", fontsize=6.3, color=MUTED, transform=ax.transAxes)
    ax.set_yticks(ys, list(names.values()))
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_ylim(-0.56, len(names) - 0.48)
    ax.set_xlabel(unit)
fig.text(
    0.16,
    0.03,
    f"a 的删校偏移全范围为 {values.min():+.3f} 至 {values.max():+.3f} 个全样本标准误；阴影为中央 95% 经验范围。".replace(
        "-", "−"
    ),
    color=MUTED,
    fontsize=6.5,
)
save(fig, "figS5_school_influence", outdir=SUPP, dpi=600)
