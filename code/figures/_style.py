"""Shared Chinese typography, panel layout and vector export."""

from pathlib import Path
import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reporting import result, WORK

FIG = WORK / "figures"
SUPP = FIG / "supplementary"


def save(fig, name, outdir, dpi):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=dpi)
    plt.close(fig)


WIDTH = 183 / 25.4
INK = "#172c36"
MUTED = "#475b65"
GRAPHITE = "#46505c"
RULE = "#8a99a3"
GRID = "#e0e6e8"
PALE = "#f0f4f4"
TEAL = "#007f72"
TEAL_LIGHT = "#dfeee9"
ORANGE = "#b45012"
ORANGE_LIGHT = "#f4e6db"
BLUE = "#295f91"
PURPLE = "#72518c"
WHITE = "#ffffff"

SPEC = {
    "main": "主分析",
    "strict": "学生不降",
    "enrollment100": "学生不降",
    "two_year": "前两年",
    "large20": "全职≥100、两轨≥20",
    "large": "全职≥100、两轨≥10",
    "twenty": "非终身轨新聘≥20",
    "min20": "两轨各≥20",
    "all_controls": "全部对照",
    "growth": "平衡学生增长",
    "bounded": "学生增幅封顶",
    "two_pre": "两期作基准",
    "merged": "合并合同",
    "faculty100": "全职≥100",
    "EBM": "可解释提升机",
}


def paper_style():
    plt.style.use(str(Path(__file__).with_name("paper.mplstyle")))
    mpl.rcParams.update({"lines.linewidth": 1.3, "lines.markersize": 3.5})
    font_dir = Path(os.getenv("FIGURE_FONT_DIR", Path.home() / ".local/share/fonts"))
    for path in sorted(font_dir.glob("NotoSansSC-*.ttf")):
        font_manager.fontManager.addfont(path)
    families = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["Noto Sans SC", "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei"]
    family = next((name for name in candidates if name in families), None)
    if family is None:
        raise RuntimeError("Install Noto Sans SC or set FIGURE_FONT_DIR to its font directory.")
    mpl.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.55,
            "axes.labelsize": 7.6,
            "axes.labelpad": 3.5,
            "axes.titlesize": 8.8,
            "axes.grid": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.unicode_minus": True,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "savefig.bbox": None,
            "svg.hashsalt": "ipeds-research-figures",
        }
    )
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1797120000")


def figure(
    height,
    widths=(1, 1),
    heights=(1,),
    left=0.125,
    right=0.975,
    top=0.905,
    bottom=0.115,
    wspace=0.34,
    hspace=0.68,
):
    fig = plt.figure(figsize=(WIDTH, height))
    gs = fig.add_gridspec(
        len(heights),
        len(widths),
        width_ratios=widths,
        height_ratios=heights,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        wspace=wspace,
        hspace=hspace,
    )
    return fig, gs


def panel(ax, letter, title, sub=None, title_x=0):
    x = title_x
    ax.annotate(
        letter,
        (x, 1),
        xycoords="axes fraction",
        xytext=(0, 14),
        textcoords="offset points",
        fontsize=9.4,
        weight="bold",
        va="baseline",
    )
    ax.annotate(
        title,
        (x, 1),
        xycoords="axes fraction",
        xytext=(13, 14),
        textcoords="offset points",
        fontsize=8.5,
        weight="bold",
        va="baseline",
    )
    if sub:
        ax.annotate(
            sub,
            (x, 1),
            xycoords="axes fraction",
            xytext=(0, 4),
            textcoords="offset points",
            color=MUTED,
            fontsize=6.8,
            va="baseline",
        )
    return ax


def clean(ax, grid="x", categorical=None):
    ax.minorticks_off()
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.55, alpha=0.9)
    if categorical == "y":
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.yaxis.set_minor_locator(NullLocator())
    if categorical == "x":
        ax.tick_params(axis="x", length=0, pad=4)
    return ax


def reference(ax, value=0, axis="x", color=RULE, ls=(0, (2, 2))):
    draw = ax.axvline if axis == "x" else ax.axhline
    draw(value, color=color, linewidth=0.72, linestyle=ls, zorder=1)


def horizontal_ci(ax, y, x, lo, hi, color=TEAL, marker="o", solid=True, ms=4.3):
    ax.errorbar(
        x,
        y,
        xerr=[[x - lo], [hi - x]],
        fmt=marker,
        ms=ms,
        color=color,
        mfc=color if solid else WHITE,
        mec=color,
        mew=0.8,
        capsize=2,
        elinewidth=0.95,
        linewidth=0,
        zorder=4,
    )


def vertical_ci(ax, x, y, lo, hi, color=TEAL, marker="o", solid=True, ms=4.3):
    ax.errorbar(
        x,
        y,
        yerr=[[y - lo], [hi - y]],
        fmt=marker,
        ms=ms,
        color=color,
        mfc=color if solid else WHITE,
        mec=color,
        mew=0.8,
        capsize=2,
        elinewidth=0.95,
        linewidth=0,
        zorder=4,
    )


def nfmt(value):
    return f"{int(value):,}"


def nlabel(row):
    return f"n = {nfmt(row.n)} 校年 / {nfmt(row.schools)} 校"


def effect(row, digits=2, signed=True):
    fmt = "+" if signed else ""
    return f"{row.estimate:{fmt}.{digits}f} [{row.lo:.{digits}f}, {row.hi:.{digits}f}]".replace("-", "−")


def formal(frame, id):
    return frame[frame.id.eq(id)].sort_values("ordering").reset_index(drop=True)


def group_columns(frame):
    return frame.rename(
        columns={
            f"{source}_{key}": f"{target}_{key}"
            for source, target in [("ref", "g0"), ("event", "g1")]
            for key in ["estimate", "lo", "hi", "se"]
        }
    )


def group_plot(ax, rows, labels, colors=(GRAPHITE, TEAL), spread=0.115):
    """Adjusted group means with their own intervals and a connector within outcome."""
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows.itertuples()):
        ax.plot([r.g0_estimate, r.g1_estimate], [y + spread, y - spread], color=RULE, lw=0.8, zorder=2)
        horizontal_ci(ax, y + spread, r.g0_estimate, r.g0_lo, r.g0_hi, colors[0], "s", False)
        horizontal_ci(ax, y - spread, r.g1_estimate, r.g1_lo, r.g1_hi, colors[1])
    clean(ax, categorical="y")
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.55, len(rows) - 0.44)


def spec_plot(ax, rows, labels=None, colors=None, counts=True, scale=None):
    """Aligned intervals for formal contrast rows, with a filled symbol for main results."""
    ys = np.arange(len(rows))[::-1]
    labels = labels if labels is not None else [SPEC[s] for s in rows.spec]
    colors = colors or [TEAL] * len(rows)
    reference(ax)
    for y, row, color in zip(ys, rows.itertuples(), colors):
        primary = row.spec == "main"
        if primary:
            ax.axhspan(y - 0.32, y + 0.32, color=PALE, zorder=0)
        horizontal_ci(ax, y, row.estimate, row.lo, row.hi, color, "o" if primary else "D", primary)
        if counts:
            ax.text(
                1.035,
                y,
                nfmt(row.n),
                fontsize=6.6,
                va="center",
                ha="left",
                color=MUTED,
                transform=ax.get_yaxis_transform(),
            )
    clean(ax, categorical="y")
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.55, len(rows) - 0.43)
    if scale:
        ax.set_xlim(*scale)
    if counts:
        ax.text(1.035, 1.018, "校年", color=MUTED, fontsize=6.4, ha="left", transform=ax.transAxes)


def spec_matrix(fig, slot, frames, headings, labels, scale, ticks, xlabel, colors):
    """Draw rows of checks as aligned small multiples with a common quantitative scale."""
    sub = slot.subgridspec(1, len(frames), wspace=0.24)
    axes = [fig.add_subplot(sub[0, c]) for c in range(len(frames))]
    for i, (ax, frame, heading, color) in enumerate(zip(axes, frames, headings, colors)):
        spec_plot(
            ax,
            frame,
            labels=labels if i == 0 else [""] * len(labels),
            colors=[color] * len(labels),
            counts=False,
            scale=scale,
        )
        ax.set_xticks(ticks)
        ax.text(
            0.5,
            1.025,
            heading,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            weight="bold",
            color=color,
            fontsize=7,
        )
    if xlabel:
        fig.canvas.draw()
        box0, box1 = axes[0].get_position(), axes[-1].get_position()
        fig.text((box0.x0 + box1.x1) / 2, box0.y0 - 0.04, xlabel, ha="center", va="top", fontsize=7.6)
    return axes


def group_legend(ax, labels, colors=(GRAPHITE, TEAL), **kwargs):
    items = [
        Line2D([], [], ls="", marker=m, color=c, mfc=f, ms=4.5, label=label)
        for m, c, f, label in zip(("s", "o"), colors, (WHITE, colors[1]), labels)
    ]
    return ax.legend(handles=items, ncol=2, handletextpad=0.28, columnspacing=1.0, **kwargs)
