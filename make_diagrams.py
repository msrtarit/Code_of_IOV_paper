"""Draws the two schematic diagrams used in the thesis (pipeline and BSAN / GRL-BSAN architecture)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY, INK = "#dce8fb", "#fde6d3", "#eef0f2", "#1f2933"


def box(ax, x, y, w, h, text, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=INK, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, wrap=True)


def arrow(ax, p, q, text=None, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1, color=INK, linestyle=ls))
    if text:
        ax.text((p[0] + q[0]) / 2 + 0.05, (p[1] + q[1]) / 2, text, fontsize=7.5, color=INK, va="center")


# ---------------- pipeline
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.set_xlim(0, 11); ax.set_ylim(0, 4.2); ax.axis("off")
top = [("CICIoV2024 (Ford)\n1.41 M frames\n6 classes", GREY), ("CAD deduplication\nkey = CAN ID + D0..D7", BLUE),
       ("Per-frame features\nID, D0..D7, entropy,\nvariance, mean, #zeros", BLUE),
       ("Evaluation protocols\nP1 random split (raw)\nP2 signature-grouped (raw)\nP3 deduplicated CV", ORANGE)]
for i, (t, c) in enumerate(top):
    box(ax, 1.3 + i * 2.8, 3.1, 2.3, 1.3, t, c)
    if i:
        arrow(ax, (1.3 + (i - 1) * 2.8 + 1.15, 3.1), (1.3 + i * 2.8 - 1.15, 3.1))
bot = [("Car-Hacking (Kia)\nunlabeled half: adaptation\nlabeled half: evaluation", GREY),
       ("Models: lookup rules, RF,\nXGBoost, MLP, CNN, LSTM,\nSelf-Attention, BSAN, GRL-BSAN", BLUE),
       ("Cross-vehicle transfer\nFord -> Kia\n(binary detection)", ORANGE),
       ("Explainability\nSHAP / LIME, attribution\nconsistency vs. chance", ORANGE)]
for i, (t, c) in enumerate(bot):
    box(ax, 1.3 + i * 2.8, 0.9, 2.3, 1.3, t, c)
arrow(ax, (9.7, 2.45), (4.1, 1.55))
arrow(ax, (2.45, 0.9), (2.95, 0.9))
arrow(ax, (5.25, 0.9), (5.75, 0.9))
arrow(ax, (8.05, 0.9), (8.55, 0.9))
fig.tight_layout(); fig.savefig(OUT / "fig_pipeline.png", dpi=300); plt.close(fig)

# ---------------- architecture
fig, ax = plt.subplots(figsize=(8, 6.4))
ax.set_xlim(0, 8); ax.set_ylim(0, 6.4); ax.axis("off")
toks = ["[CLS]", "ID", "D0", "...", "D7", "H", "σ²", "μ", "#0"]
for i, t in enumerate(toks):
    box(ax, 0.6 + i * 0.85, 5.8, 0.7, 0.5, t, GREY if i else ORANGE, fs=8)
ax.text(4.0, 6.25, "one token per input feature:  e_j = x_j · w_j + b_j", ha="center", fontsize=8.5)
box(ax, 4.0, 4.6, 7.6, 0.7, "2 × Transformer block  (pre-LayerNorm, 4-head self-attention, GELU feed-forward, residuals)\n"
    "d = 32", BLUE)
for i in range(len(toks)):
    arrow(ax, (0.6 + i * 0.85, 5.55), (0.6 + i * 0.85, 4.95))
box(ax, 4.0, 3.5, 3.0, 0.6, "LayerNorm([CLS] output) = z", BLUE)
arrow(ax, (4.0, 4.25), (4.0, 3.8))
box(ax, 2.0, 2.1, 3.0, 0.8, "Attack classifier\n(6 classes, class-weighted CE)", ORANGE)
box(ax, 6.0, 2.6, 2.6, 0.55, "Gradient reversal layer  (−λ)", GREY)
box(ax, 6.0, 1.6, 2.6, 0.7, "Domain discriminator\nFord vs. Kia (BCE)", ORANGE)
arrow(ax, (3.4, 3.2), (2.2, 2.5))
arrow(ax, (4.6, 3.2), (5.8, 2.88))
arrow(ax, (6.0, 2.32), (6.0, 1.95))
ax.text(6.0, 0.9, "GRL-BSAN only\n(trained with unlabeled Kia frames)", ha="center", fontsize=8, style="italic")
ax.text(2.0, 1.2, "BSAN = this path alone", ha="center", fontsize=8, style="italic")
fig.tight_layout(); fig.savefig(OUT / "fig_architecture.png", dpi=300); plt.close(fig)
print("diagrams written to", OUT)
