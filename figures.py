"""Plot source checks, prediction shifts and treatment timing."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sources import WORK, OUT

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8496A0",
        "axes.linewidth": 0.65,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "text.color": "#193044",
        "axes.labelcolor": "#193044",
        "xtick.color": "#344A58",
        "ytick.color": "#344A58",
    }
)
ink = "#193044"
teal = "#00736A"
orange = "#AB4921"
blue = "#416999"
shade = "#E4EBEE"
dest = OUT / "figures"
dest.mkdir(parents=True, exist_ok=True)


def read(n):
    return json.loads((OUT / n).read_text(encoding="utf8"))


assert read("verification.json")["status"] == "passed"


def finish(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extent = fig.get_tightbbox(renderer)
    w, h = fig.get_size_inches()
    assert min(extent.x0, extent.y0, w - extent.x1, h - extent.y1) > -0.005, (name, extent)
    fig.savefig(
        dest / (name + ".pdf"),
        metadata={"Creator": "Clinical data preprocessing", "CreationDate": None},
    )
    plt.close(fig)


def clean(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=0.65, color=shade)
    ax.tick_params(labelsize=9)


def source():
    d = read("input.json")["baseline_source"]
    order = ["BMI", "updrs2_score", "moca", "stai_state", "PDTRTMNT", "gds", "ess"]
    labels = [
        "Body mass index",
        "Daily motor function",
        "Cognitive screen",
        "State anxiety",
        "Treatment",
        "Depression",
        "Sleepiness",
    ]
    fig, ax = plt.subplots(figsize=(6.28, 3.55))
    fig.subplots_adjust(left=0.257, right=0.944, bottom=0.195, top=0.835)
    left = np.zeros(len(order))
    y = np.arange(len(order))
    for name, color in [
        ("After baseline", orange),
        ("Too early", blue),
        ("Quality or source", teal),
    ]:
        heights = []
        for col in order:
            v = d[col]
            other = sum(
                value
                for k, value in v.items()
                if k not in ["release_missing", "kept", "late", "early"]
            )
            heights.append(
                v.get("late", 0)
                if name.startswith("After")
                else v.get("early", 0)
                if name.startswith("Too")
                else other
            )
        ax.barh(y, heights, height=0.57, left=left, color=color, label=name)
        left += heights
    for i, x in enumerate(left):
        ax.text(x + 0.24, i, str(int(x)), va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 16)
    ax.set_xticks(np.arange(0, 17, 2))
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=6)
    clean(ax, "x")
    ax.set_xlabel("Participants with a released value withheld", labelpad=7)
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="upper center",
        fontsize=9,
        bbox_to_anchor=(0.51, 0.99),
        columnspacing=1.2,
        handletextpad=0.45,
        handlelength=1.15,
    )
    finish(fig, "form_checks")


def shifts():
    fig, axes = plt.subplots(1, 2, figsize=(6.28, 3.37))
    fig.subplots_adjust(left=0.101, right=0.972, bottom=0.30, top=0.838, wspace=0.21)
    for i, (kind, limit, ticks, label, title) in enumerate(
        [
            ("motor", 0.4, [0, 0.1, 0.2, 0.3, 0.4], "Absolute change (points)", "A   Motor score"),
            (
                "cognition",
                6,
                [0, 1, 2, 3, 4, 5, 6],
                "Absolute change (percentage points)",
                "B   Cognitive risk",
            ),
        ]
    ):
        ax = axes[i]
        p = np.load(WORK / (kind + "_common.npz"))
        for nm, desc, col, line in [
            ("workflow", "Full workflow", teal, "-"),
            ("sources", "Source and timing checks", blue, "--"),
        ]:
            vals = np.sort(np.abs(p[nm] - p["direct"]).ravel() * (100 if i else 1))
            ax.step(
                np.r_[0, vals],
                100 * (1 - np.arange(len(vals) + 1) / len(vals)),
                lw=1.6,
                color=col,
                where="post",
                linestyle=line,
                label=desc,
            )
        ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", pad=9)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, 101)
        ax.set_xticks(ticks)
        if kind == "motor":
            ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(label, labelpad=5, fontsize=9.1)
        if i == 0:
            ax.set_ylabel("Predictions exceeding change (%)", labelpad=5, fontsize=9.1)
        else:
            ax.tick_params(labelleft=False)
        clean(ax)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        frameon=False,
        loc="lower center",
        fontsize=8.9,
        bbox_to_anchor=(0.5, 0.001),
        columnspacing=1.1,
        handletextpad=0.45,
        handlelength=1.6,
    )
    finish(fig, "prediction_shift")


def cumulative():
    from lifelines import KaplanMeierFitter

    tx = pd.read_parquet(WORK / "tx.parquet").dropna(subset=["verified_time", "nominal_time"])
    fig, ax = plt.subplots(figsize=(6.28, 3.82))
    fig.subplots_adjust(left=0.122, right=0.953, bottom=0.18, top=0.853)
    clean(ax)
    ax.axvspan(24, 27, color="#EAF3F1", lw=0)
    for h in [24, 27]:
        ax.axvline(h, ls=":", lw=0.8, color="#6C8785")
    for key, desc, col, ls in [
        ("nominal", "Scheduled visit", orange, "--"),
        ("verified", "Source assessment", teal, "-"),
    ]:
        fit = KaplanMeierFitter().fit(tx[key + "_time"], tx[key + "_event"])
        t = np.arange(0, 40)
        ax.step(t, 100 * (1 - fit.predict(t)), where="post", lw=1.9, ls=ls, color=col, label=desc)
        for month in [24, 27]:
            ax.scatter(
                month,
                100 * (1 - fit.predict(month)),
                s=23,
                color=col,
                zorder=4,
                edgecolor="white",
                linewidth=0.45,
            )
    ax.set_xlim(0, 39)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 6, 12, 18, 24, 27, 30, 36])
    ax.set_xlabel("Months from baseline", labelpad=6)
    ax.set_ylabel("First treatment record (%)", labelpad=6)
    ax.text(25.5, 9, "24–27", fontsize=8.8, color=teal, ha="center", fontweight="bold")
    info = read("longitudinal.json")["tx"]["common"]
    planned = 100 * info["nominal"]["risk24"]
    dated = 100 * info["verified"]["risk24"]
    ax.annotate(
        f"{planned:.1f}%",
        (24, planned),
        (18.3, 88.8),
        ha="center",
        va="center",
        color=orange,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": orange, "lw": 0.8},
    )
    ax.annotate(
        f"{dated:.1f}%",
        (24, dated),
        (30.1, 51),
        ha="center",
        va="center",
        color=teal,
        weight="bold",
        arrowprops={"arrowstyle": "-", "color": teal, "lw": 0.8},
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=2,
        frameon=False,
        loc="upper center",
        fontsize=9.5,
        bbox_to_anchor=(0.52, 0.995),
        columnspacing=2.1,
        handletextpad=0.6,
        handlelength=2.1,
    )
    finish(fig, "treatment_timing")


if __name__ == "__main__":
    source()
    shifts()
    cumulative()
