"""Draw only from the verified tables. Requires matplotlib and audit_panel_alignment."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from audit_panel_alignment import require_matplotlib_panel_alignment
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
TABLES = HERE / "results"
FIG = HERE / "figures"
QA = HERE / "qa"
BLUE, ORANGE, GREY = "#006B85", "#B85016", "#566372"
INK = "#202F3C"


def table(name):
    path = TABLES / f"{name}.csv"
    receipt = json.loads((TABLES / "receipt.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["table_sha256"][path.name]:
        raise ValueError(f"Table drift: {name}")
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def export(fig, name):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=QA / f"{name}.alignment.json", strict=True)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    fig.savefig(FIG / f"{name}.svg", facecolor="white")
    fig.savefig(FIG / f"{name}.png", dpi=600, facecolor="white")
    plt.close(fig)


def style(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linewidth=0.45, color="#DFE6EA")


def intervals(ax, data, scale, colors, markers):
    ax.axvline(0, color="#8C99A3", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    for i, (r, c, m) in enumerate(zip(data, colors, markers, strict=True)):
        lo, mid, hi = [float(r[k]) * scale for k in ("lo", "delta", "hi")]
        ax.plot([lo, hi], [i, i], lw=1.35, color=c, solid_capstyle="round", zorder=2)
        ax.plot(mid, i, marker=m, ms=5.6, mec="white", mew=0.65, mfc=c, zorder=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.margins(x=0.09)


def paired(zh):
    rows = table("contrasts")
    main = [r for r in rows if r["metric"] == "transitions"]
    labels = [r["a"] + " − " + r["b"] for r in main]
    fig, axs = plt.subplots(1, 2, figsize=(180 / 25.4, 82 / 25.4))
    fig.subplots_adjust(left=0.124, right=0.97, bottom=0.205, top=0.864, wspace=0.18)
    for i, (ax, metric) in enumerate(zip(axs, ("transitions", "fp_min"))):
        data = [r for r in rows if r["metric"] == metric]
        style(ax, labels if not i else [""] * len(data))
        intervals(ax, data, 1 if i else 100, [BLUE] * 3 + [GREY] * 5, ["o"] * 3 + ["D"] * 5)
        ax.text(
            -0.035,
            1.05,
            "ab"[i],
            fontfamily="Arial",
            fontweight="bold",
            fontsize=10,
            transform=ax.transAxes,
        )
        ax.set_title(
            (
                ["正确转移率之差", "每源误报段率之差"]
                if zh
                else ["Correct transition rate", "False alarm rate per source"]
            )[i],
            pad=9,
            fontsize=8.5,
        )
        ax.set_xlabel(
            (
                ["差值（百分点）", "差值（段 / 分钟）"]
                if zh
                else ["Difference (percentage points)", "Difference (episodes per minute)"]
            )[i],
            labelpad=6,
        )
    export(fig, "01_paired_" + ("zh" if zh else "en"))


def coverage(zh):
    data = table("summary")
    fig, ax = plt.subplots(figsize=(155 / 25.4, 96 / 25.4))
    fig.subplots_adjust(left=0.20, right=0.958, bottom=0.165, top=0.855)
    config = "script/jev_sampling/TA-V31-9_M0-M8_实验配置与预检_20270101.json"
    raw = (HERE / "../../../.." / config).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != json.loads((HERE / "manifest.json").read_bytes())["code_and_data"][config]
    ):
        raise ValueError("Sampling configuration drift")
    spec = json.loads(raw)
    configs = spec["configs"]
    if [r["config"] for r in data] != [c["id"] for c in configs]:
        raise ValueError("Order drift")
    style(ax, [""] * len(data))
    for y, c in enumerate(configs):
        labels = (
            c["id"],
            f"{c['history_k']}+{c['recent_k']}",
            f"{c['recent_window_sec']:g} s" if c["recent_k"] else "—",
        )
        for x, label in zip((-0.196, -0.116, -0.041), labels, strict=True):
            ax.text(x, y, label, ha="center", va="center", transform=ax.get_yaxis_transform())
    names = (
        ["断后帧 ≥ 2", "0.5 s 内检出", "正确转移"]
        if zh
        else ["≥2 post-fracture frames", "Detected by 0.5 s", "Correct transition"]
    )
    for i, (metric, c, m) in enumerate(
        zip(("first_ge2", "det_05", "transitions"), (GREY, ORANGE, BLUE), ("s", "^", "o"))
    ):
        ax.scatter(
            [int(r[metric]) for r in data],
            np.arange(9) + (i - 1) * 0.30,
            label=names[i],
            s=17,
            marker=m,
            linewidths=0.9,
            edgecolors=c,
            facecolors="white" if not i else c,
            zorder=3,
        )
    ax.set_xlim(-1, 63)
    ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel(
        "来源数（共 62 个可判精确事件）" if zh else "Sources (62 observable exact events)", labelpad=6
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        columnspacing=1.4,
        handletextpad=0.3,
        fontsize=7.2,
    )
    export(fig, "02_coverage_" + ("zh" if zh else "en"))


def phase(zh):
    rows = table("P2")
    fig, ax = plt.subplots(figsize=(146 / 25.4, 77 / 25.4))
    fig.subplots_adjust(left=0.333, right=0.95, bottom=0.21, top=0.946)
    data = sorted(rows, key=lambda r: (r["metric"], r["config"]))
    groups = ["0.5 s 检出", "正确转移"] if zh else ["By 0.5 s", "Transition"]
    style(
        ax,
        [
            f"{r['config']}    {groups[int(r['metric'] == 'transitions')]}   (n = {r['n']})"
            for r in data
        ],
    )
    intervals(ax, data, 100, [ORANGE] * 4 + [BLUE] * 4, ["^"] * 4 + ["o"] * 4)
    ax.set_xlabel(
        "相位后移 0.25 s 后的配对差值（百分点）"
        if zh
        else "Paired difference after a 0.25 s shift (percentage points)",
        labelpad=6,
    )
    export(fig, "03_phase_" + ("zh" if zh else "en"))


def side_effects(zh):
    data = table("summary")
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 88 / 25.4))
    fig.subplots_adjust(left=0.080, right=0.965, bottom=0.178, top=0.848, wspace=0.18)
    labels = [r["config"] for r in data]
    pairs = (
        [["断裂模式 H2", "断裂位置 H3"], ["视频异常", "复材界面分离"]]
        if zh
        else [["Mode (H2)", "Site (H3)"], ["Video anomaly", "Delamination"]]
    )
    for i, ax in enumerate(axes):
        style(ax, labels if i == 0 else [""] * len(data))
        ax.text(
            -0.042,
            1.065,
            "ab"[i],
            fontfamily="Arial",
            fontweight="bold",
            fontsize=10,
            transform=ax.transAxes,
        )
        metrics = ("post_mode", "post_site") if i == 0 else ("anomaly", "delam")
        for j, field in enumerate(metrics):
            values = (
                [100 * int(r[field + "_ok"]) / int(r[field + "_n"]) for r in data]
                if i == 0
                else [float(r[field + "_f1"]) for r in data]
            )
            ax.scatter(
                values,
                np.arange(len(data)) + (j - 0.5) * 0.37,
                label=pairs[i][j],
                marker=["o", "D"][j],
                color=[BLUE, ORANGE][j],
                s=20,
                zorder=3,
                linewidths=0.6,
                edgecolors="white",
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.52, 1.016),
            ncol=2,
            columnspacing=1.1,
            handletextpad=0.15,
            fontsize=7.7,
        )
        ax.set_xlabel(
            (
                ["断后有效拍正确率（%）", "辅助任务正类 F1"]
                if zh
                else ["Post-fracture accuracy (%)", "Auxiliary positive-class F1"]
            )[i],
            labelpad=6,
        )
        if i == 0:
            ax.set_xlim(28, 52)
            ax.set_xticks([30, 35, 40, 45, 50])
        else:
            ax.set_xlim(-0.01, 0.41)
            ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    export(fig, "04_heads_" + ("zh" if zh else "en"))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    QA.mkdir(exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": ["Arial", "Arial Unicode MS"],
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": GREY,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
        }
    )
    for lang in [True, False]:
        paired(lang)
        coverage(lang)
        phase(lang)
        side_effects(lang)
