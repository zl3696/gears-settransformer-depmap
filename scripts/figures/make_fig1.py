"""Figure 1 of the final report: project overview (data, model changes, evaluation).

Writes docs/figures/figure1_overview.{png,pdf,svg}. Run: python scripts/figures/make_fig1.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parents[2] / "docs/figures"
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "svg.fonttype": "none", "pdf.fonttype": 42})

GRAY_E, GRAY_F = "#8c8c8c", "#f1f1f1"
BLUE_E, BLUE_F = "#2f64ad", "#e2ebf7"     # Norman / Set Transformer
ORNG_E, ORNG_F = "#c8701e", "#fbecdc"     # Replogle / DepMap / cell line
GREEN = "#2e8b57"                          # batching fix
TEXT = "#222222"

fig = plt.figure(figsize=(7.0, 3.55))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 140); ax.set_ylim(0, 71); ax.axis("off")


def box(x, y, w, h, fc, ec, lw=1.0, r=1.6, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls))


def text(x, y, s, size=7.5, weight="normal", color=TEXT, ha="center", va="center", style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, style=style, linespacing=1.25)


def arrow(x0, y0, x1, y1, color=GRAY_E, lw=1.1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def panel(x, y, label, title):
    text(x, y, label, size=10, weight="bold", ha="left")
    text(x + 4, y, title, size=8.5, weight="bold", ha="left")


# ---------------- a: data ----------------
panel(1.5, 67.5, "a", "Data")


def cells(x, y, colors, n=7):
    for i in range(n):
        ax.add_patch(Circle((x + i * 2.3, y), 0.85, fc=colors[i % len(colors)], ec="none", alpha=0.9))


box(2, 37, 34, 26, BLUE_F, BLUE_E, lw=1.1)
text(19, 59.5, "Norman (CRISPRa, K562)", size=7.8, weight="bold", color=BLUE_E)
cells(12.1, 54.3, [BLUE_E, "#7ea6dc"])
text(19, 48.2, "Single- and double-gene\nperturbations", size=7.2)
text(19, 41.2, "Held out: unseen gene pairs", size=7.2, style="italic")

box(2, 5, 34, 28.5, ORNG_F, ORNG_E, lw=1.1)
text(19, 29.8, "Replogle (CRISPRi)", size=7.8, weight="bold", color=ORNG_E)
cells(7.05, 24.6, [ORNG_E], n=4)
cells(24.05, 24.6, ["#e9ad6e"], n=4)
text(10.5, 21.4, "K562", size=6.8, color=ORNG_E)
text(27.5, 21.4, "RPE1", size=6.8, color="#b0631a")
text(19, 15.6, "Single-gene perturbations\nin two cell lines", size=7.2)
text(19, 8.6, "Held out: unseen targets", size=7.2, style="italic")

# ---------------- b: model ----------------
panel(41, 67.5, "b", "GEARS with our changes")
bx, bw, bh = 57.5, 32, 7.6
rows = [  # (y, label, fill, edge)
    (56.0, "Perturbed genes  {A, B}", GRAY_F, GRAY_E),
    (44.5, "GO-graph GNN:\nperturbation embeddings", GRAY_F, GRAY_E),
    (33.0, "Aggregate the set", BLUE_F, BLUE_E),
    (21.5, "Add to every gene embedding\n(co-expression GNN)", GRAY_F, GRAY_E),
    (10.0, "Gene-specific decoder:\npredicted expression change", GRAY_F, GRAY_E),
]
for y, label, fc, ec in rows:
    box(bx, y, bw, bh, fc, ec, lw=1.2 if ec != GRAY_E else 0.9)
    text(bx + bw / 2, y + bh / 2, label, size=7.3)
for (y0, *_), (y1, *_) in zip(rows[:-1], rows[1:]):
    arrow(bx + bw / 2, y0 - 0.1, bx + bw / 2, y1 + bh + 0.1)

# Set Transformer options (Norman)
box(93.2, 29.3, 17.2, 15.0, "white", BLUE_E, lw=1.0)
text(101.8, 41.6, "sum + MLP", size=6.3, color=GRAY_E)
text(101.8, 38.0, "Set Transformer", size=6.3, color=BLUE_E, weight="bold")
text(101.8, 33.3, "residual\nSet Transformer", size=6.3, color=BLUE_E, weight="bold")
arrow(93.0, 36.8, bx + bw + 0.2, 36.8, color=BLUE_E)

# DepMap (Replogle) into GO embedding
box(41, 44.2, 14, 8.2, ORNG_F, ORNG_E, lw=1.1)
text(48, 48.3, "DepMap\nprofile", size=6.6, color=ORNG_E, weight="bold")
arrow(55.1, 48.3, bx - 0.2, 48.3, color=ORNG_E)

# cell-line embedding (Replogle)
box(41, 21.2, 14, 8.2, ORNG_F, ORNG_E, lw=1.1)
text(48, 25.3, "Cell-line\nembedding", size=6.6, color=ORNG_E, weight="bold")
arrow(55.1, 25.3, bx - 0.2, 25.3, color=ORNG_E)

# batching fix
text(bx + bw + 1.6, 25.3, "batching\nerror fixed", size=6.4, color=GREEN, ha="left", weight="bold")

# legend
ly = 3.2
box(57, ly - 1.1, 2.6, 2.2, GRAY_F, GRAY_E, lw=0.8, r=0.5); text(60.4, ly, "unchanged GEARS", size=6.3, ha="left")
box(78, ly - 1.1, 2.6, 2.2, BLUE_F, BLUE_E, lw=0.8, r=0.5); text(81.4, ly, "Norman change", size=6.3, ha="left")
box(97, ly - 1.1, 2.6, 2.2, ORNG_F, ORNG_E, lw=0.8, r=0.5); text(100.4, ly, "Replogle changes", size=6.3, ha="left")

# ---------------- c: evaluation ----------------
panel(112, 67.5, "c", "Evaluation")
cx, cw = 112.5, 26.5
items = [
    (55.5, "Five matched splits", "train / validation / test"),
    (41.5, "Baselines", "additive, linear,\nCopy-effect (transfer)"),
    (27.5, "Metrics", "MSE and Pearson on all\nand top-20 DE genes,\ncross-line similarity"),
    (12.5, "Transfer", "K562 → RPE1\nRPE1 → K562"),
]
for y, head, body in items:
    box(cx, y - 5.5, cw, 11.5, "white", GRAY_E, lw=0.8)
    text(cx + cw / 2, y + 3.4, head, size=7.4, weight="bold")
    text(cx + cw / 2, y - 1.2, body, size=6.7)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"figure1_overview.{ext}", dpi=600 if ext == "png" else None)
print("saved")
