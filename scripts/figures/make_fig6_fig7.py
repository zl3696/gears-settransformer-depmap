"""Figures 6 and 7 of the final report: Replogle joint prediction and cross-cell-line transfer.

Reads the committed five-split summaries (mean and sample SD) and draws both figures at
the report's 6.5 in text width, so the font sizes below are the printed sizes.

usage: python scripts/figures/make_fig6_fig7.py --output-dir /absolute/external/path
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RIDGE = Path(__file__).resolve().parents[2] / "results/replogle/depmap-ridge"
JOINT = RIDGE / "joint-unseen/original-metrics/metric_summary.csv"
TRANSFER = RIDGE / "transfer/metric_summary.csv"

WIDTH = 6.5                              # in, report text width
TITLE, LABEL, VALUE, TICK, PANEL = 10, 9.5, 9.5, 9, 12  # pt
ROW = 0.325                              # in per model row
LEFT, RIGHT, GAP = 1.22, 0.14, 0.17      # in

# key in the CSV -> (label, color)
MODELS = {
    "A": ("GEARS", "#F0946A"),
    "B": ("GEARS +\ncell line", "#82CDB8"),
    "C": ("GEARS + cell\nline + DepMap", "#D985B6"),
    "DepMap ridge": ("DepMap ridge", "#72A5C8"),
    "Copy-effect": ("Copy-effect", "#808080"),
}
# metric -> (title, lower is better, axis limits, ticks, tick format)
FIG6 = {
    "mse_de": ("DE\nMSE ↓", True, (0.06, 0.16), (0.06, 0.11, 0.16), "%.2f"),
    "response_pearson": ("Pearson\ndelta ↑", False, (0.50, 0.65), (0.50, 0.65), "%.2f"),
    "similarity_mae": ("Cross-cell-line\nsimilarity MAE ↓", True, (0.10, 0.70), (0.1, 0.4, 0.7), "%.1f"),
    "pearson_de": ("DE-gene expression\nPearson ↑", False, (0.82, 0.90), (0.82, 0.86, 0.90), "%.2f"),
}
FIG7 = {
    "mse": ("All-gene\nMSE ↓", True, (0.00, 0.035), (0.00, 0.03), "%.2f"),
    "mse_de": ("DE\nMSE ↓", True, (0.00, 0.20), (0.0, 0.1, 0.2), "%.1f"),
    "response_pearson": ("Pearson\ndelta ↑", False, (0.25, 0.85), (0.3, 0.8), "%.1f"),
    "pearson": ("All-gene expr.\nPearson ↑", False, (0.94, 1.00), (0.94, 1.00), "%.2f"),
    "pearson_de": ("DE-gene expr.\nPearson ↑", False, (0.60, 1.00), (0.6, 0.8, 1.0), "%.1f"),
}


def three_sigfigs(x):
    """0.1 -> 0.100, 0.00848 -> 0.00848."""
    digits = 2
    while abs(x) < 10 ** -(digits - 2):
        digits += 1
    return f"{x:.{digits}f}"


def draw_panel(fig, rows, metrics, models, top, height, titles, ticks):
    """One block of model rows. `rows` maps (model, metric) to (mean, sd)."""
    plot = (WIDTH - LEFT - RIGHT - GAP * len(metrics)) / len(metrics)
    for k, (metric, (title, lower, limits, marks, form)) in enumerate(metrics.items()):
        left = LEFT + GAP + k * (plot + GAP)
        ax = fig.add_axes([left / WIDTH, (height - top - ROW * len(models)) / height,
                           plot / WIDTH, ROW * len(models) / height])
        ax.set_xlim(limits)
        ax.set_ylim(len(models) - 0.45, -0.55)
        means = {m: rows[m, metric][0] for m in models}
        best = (min if lower else max)(means, key=means.get)
        for y, model in enumerate(models):
            mean, sd = rows[model, metric]
            ax.errorbar(mean, y + 0.22, xerr=sd, fmt="o", ms=3.2, lw=1.4, capsize=2.6, capthick=1.4,
                        color=MODELS[model][1], clip_on=False)
            # keep the label inside its own column when the point sits at an edge
            span = limits[1] - limits[0]
            half = 0.5 * (0.40 if mean >= 0.1 else 0.47 if mean >= 0.01 else 0.54) / plot * span
            slack = 0.08 / plot * span
            x = min(max(mean, limits[0] + half - slack), limits[1] - half + slack)
            ax.text(x, y - 0.17, three_sigfigs(mean), ha="center", va="center", fontsize=VALUE,
                    fontweight="bold" if model == best else "normal")
            if k == 0:
                fig.text(LEFT / WIDTH, (height - top - ROW * (y + 0.62)) / height, MODELS[model][0],
                         ha="right", va="center", fontsize=LABEL, linespacing=0.95)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks(marks, [form % m for m in marks] if ticks else [""] * len(marks))
        ax.tick_params(axis="x", length=2.5, labelsize=TICK, pad=2)
        # end labels stay inside their column, so neighbouring axes do not collide
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        if titles:
            ax.text(0.5, 1 + 0.05 / (ROW * len(models)), title, transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=TITLE, linespacing=1.0)


def read(path, keep):
    with open(path, newline="") as handle:
        return {(r["model"], r["metric"]): (float(r["mean"]), float(r["sample_sd"]))
                for r in csv.DictReader(handle) if keep(r)}


def save(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=400, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    folder = parser.parse_args().output_dir
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})

    head, foot = 0.42, 0.24              # in, metric titles and tick labels
    models = ["A", "B", "C", "DepMap ridge"]
    height = head + ROW * len(models) + foot
    fig = plt.figure(figsize=(WIDTH, height))
    draw_panel(fig, read(JOINT, lambda r: r["scope"] in ("overall", "cross_line")), FIG6, models,
               head, height, titles=True, ticks=True)
    save(fig, folder, "figure6_replogle_joint")

    # Both directions share the metric titles and the axes, which leaves room for larger text.
    models.append("Copy-effect")
    block, between = ROW * len(models), 0.36
    height = head + block + between + block + foot
    fig = plt.figure(figsize=(WIDTH, height))
    for direction, letter, name, top in [("k562_to_rpe1", "a", "K562 → RPE1", head),
                                         ("rpe1_to_k562", "b", "RPE1 → K562", head + block + between)]:
        rows = read(TRANSFER, lambda r: r["direction"] == direction)
        draw_panel(fig, rows, FIG7, models, top, height, titles=letter == "a", ticks=letter == "b")
        y = (height - top + 0.12) / height
        fig.text(0.02 / WIDTH, y, letter, fontsize=PANEL, fontweight="bold", va="center")
        fig.text(0.19 / WIDTH, y, name, fontsize=LABEL, fontweight="bold", va="center")
    save(fig, folder, "figure7_replogle_transfer")


if __name__ == "__main__":
    main()
