"""Figure A2 of the final report: data overview.

a, cells per perturbation in Norman and Replogle. b, for each of the 843 shared Replogle
targets, the Pearson correlation between the measured K562 and RPE1 responses (mean
expression minus that line's control mean, over all expression genes). This is the same
definition as `measured_similarity` in the joint-unseen evaluation.

usage: python scripts/figures/make_eda.py --expression /abs/expression.h5ad --output-dir /abs/out
`expression.h5ad` is the paired panel from `scripts/replogle_data.py prepare`.
"""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix

NORMAN = Path(__file__).resolve().parents[2] / "splits/norman/conditions.csv"
WIDTH, HEIGHT = 6.5, 1.95                # in, printed size
TEXT, TICK, PANEL = 10, 9, 12            # pt
BLUE, ORANGE, GREEN, GRAY = "#2f64ad", "#c8701e", "#4f9d86", "#222222"


def norman_counts():
    with open(NORMAN, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {kind: np.array([int(r["cell_count"]) for r in rows if r["condition_type"] == kind])
            for kind in ("single", "pair")}


def replogle(path):
    """Targets, cells per target and response vectors (line -> targets x genes)."""
    with h5py.File(path, "r") as f:
        x = csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
                       shape=tuple(f["X"].attrs["shape"]))
        obs = {k: (f["obs"][k]["categories"].asstr()[:], f["obs"][k]["codes"][:])
               for k in ("target", "cell_line")}
    names, target = obs["target"]
    lines, line = obs["cell_line"]
    control = list(names).index("ctrl")
    keep = np.arange(len(names)) != control
    counts, responses = {}, {}
    for k, name in enumerate(lines):
        cells = np.flatnonzero(line == k)
        groups = csr_matrix((np.ones(len(cells)), (target[cells], np.arange(len(cells)))),
                            shape=(len(names), len(cells)))
        n = np.asarray(groups.sum(axis=1)).ravel()
        means = (groups @ x[cells].astype(np.float64)).toarray() / n[:, None]
        counts[name] = n[keep].astype(int)
        responses[name] = (means - means[control])[keep]
    return names[keep], counts, responses


def row_pearson(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))


def draw(groups, similarity, folder):
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    a = fig.add_axes([1.18 / WIDTH, 0.44 / HEIGHT, 2.12 / WIDTH, 1.34 / HEIGHT])
    b = fig.add_axes([4.12 / WIDTH, 0.44 / HEIGHT, 2.26 / WIDTH, 1.34 / HEIGHT])

    rng = np.random.default_rng(0)       # vertical jitter only
    for y, (_, values, color) in enumerate(groups):
        a.scatter(values, y + rng.uniform(-0.27, 0.27, len(values)), s=2.5, color=color, alpha=0.35, lw=0)
        median = np.median(values)
        a.plot([median] * 2, [y - 0.36, y + 0.36], color=GRAY, lw=1.6)
        a.text(5600, y, f"{int(median + 0.5)}", ha="right", va="center", fontsize=TICK)
    a.set(xscale="log", xlim=(10, 6000), ylim=(len(groups) - 0.45, -0.55))
    a.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    a.minorticks_off()
    a.text(5600, -0.62, "median", ha="right", va="bottom", fontsize=TICK)
    a.set_yticks(range(len(groups)), [g[0] for g in groups])
    a.set_xlabel("Cells per perturbation", fontsize=TEXT, labelpad=2)
    a.tick_params(axis="y", length=0)

    counts, *_ = b.hist(similarity, bins=np.linspace(-0.3, 0.9, 25), color=ORANGE, alpha=0.75, ec="white", lw=0.5)
    assert counts.sum() == len(similarity), "histogram range drops targets"
    median = np.median(similarity)
    b.axvline(median, color=GRAY, lw=1.6)
    b.text(median + 0.03, 0.99, f"median {median:.2f}", transform=b.get_xaxis_transform(),
           va="top", fontsize=TICK)
    b.set_ylim(0, b.get_ylim()[1] * 1.12)
    b.set_xlim(-0.32, 1.0)
    b.set_xticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0], ["−0.25", "0", "0.25", "0.5", "0.75", "1"])
    b.set_xlabel("K562–RPE1 response correlation", fontsize=TEXT, labelpad=2)
    b.set_ylabel("Targets", fontsize=TEXT, labelpad=2)

    for ax, letter, x in ((a, "a", 0.02), (b, "b", 3.50)):
        ax.tick_params(labelsize=TICK, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(x / WIDTH, 1.86 / HEIGHT, letter, fontsize=PANEL, fontweight="bold", va="center")
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"figure_eda.{suffix}", dpi=400, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--expression", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    norman = norman_counts()
    targets, counts, responses = replogle(args.expression)
    similarity = row_pearson(responses["K562"], responses["RPE1"])
    draw([("Norman\nsingle genes", norman["single"], BLUE), ("Norman\ngene pairs", norman["pair"], BLUE),
          ("Replogle\nK562", counts["K562"], ORANGE), ("Replogle\nRPE1", counts["RPE1"], GREEN)],
         similarity, args.output_dir)
    with open(args.output_dir / "replogle_target_similarity.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "k562_cells", "rpe1_cells", "measured_similarity"])
        writer.writerows(zip(targets, counts["K562"], counts["RPE1"], similarity))
    for name, values in {**norman, **counts, "similarity": similarity}.items():
        print(name, len(values), "min %.4g q05 %.4g median %.4g q95 %.4g max %.4g" %
              tuple(np.percentile(values, [0, 5, 50, 95, 100])), "mean %.4g" % values.mean())


if __name__ == "__main__":
    main()
