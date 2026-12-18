"""
make_diagrams.py
=================
Generates the architecture diagrams used in the presentation-prep Word
document. Run once to (re)produce the PNGs in this folder.

Not part of the ML pipeline -- a documentation utility only.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).parent

NAVY   = "#1e3a5f"
BLUE   = "#eef2ff"
BLUEE  = "#4338ca"
GREEN  = "#ecfdf5"
GREENE = "#059669"
AMBER  = "#fffbeb"
AMBERE = "#d97706"
GRAY   = "#374151"


def box(ax, cx, cy, w, h, text, fc=BLUE, ec=BLUEE, fontsize=10.5, lw=1.6):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
             color="#111827", zorder=3, linespacing=1.35)
    return (cx, cy)


def varrow(ax, x, y1, y2, color=GRAY, lw=1.6, style="-|>"):
    a = FancyArrowPatch((x, y1), (x, y2), arrowstyle=style, mutation_scale=16,
                         color=color, lw=lw, zorder=1)
    ax.add_patch(a)


def harrow(ax, y, x1, x2, color=GRAY, lw=1.6, style="-|>"):
    a = FancyArrowPatch((x1, y), (x2, y), arrowstyle=style, mutation_scale=16,
                         color=color, lw=lw, zorder=1)
    ax.add_patch(a)


def new_fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# ══════════════════════════════════════════════════════════════════
# DIAGRAM 1 -- End-to-end system
# ══════════════════════════════════════════════════════════════════

def diagram_system_overview():
    fig, ax = new_fig(11, 3.2)
    y = 1.6
    xs = [1.1, 3.3, 5.6, 7.9, 9.8]
    labels = ["Raw audio\n(mic / file)",
              "Feature\nextraction\n(250-dim/frame)",
              "Shared\nMHA-CRNN-BiGRU\n+ FiLM network",
              "Language ID\nhead", ""]
    box(ax, xs[0], y, 1.7, 1.3, labels[0], fc=AMBER, ec=AMBERE)
    box(ax, xs[1], y, 2.0, 1.3, labels[1])
    box(ax, xs[2], y, 2.5, 1.5, labels[2], fc=GREEN, ec=GREENE)
    harrow(ax, y, xs[0] + 0.85, xs[1] - 1.0)
    harrow(ax, y, xs[1] + 1.0, xs[2] - 1.25)

    # two outputs branching from the shared network
    box(ax, xs[3], y + 0.85, 1.7, 0.9, "Language\n(4-way softmax)", fc=AMBER, ec=AMBERE, fontsize=9.5)
    box(ax, xs[3], y - 0.85, 1.7, 0.9, "Emotion\n(4-way softmax)", fc=GREEN, ec=GREENE, fontsize=9.5)
    harrow(ax, y + 0.85, xs[2] + 1.25, xs[3] - 0.85)
    harrow(ax, y - 0.85, xs[2] + 1.25, xs[3] - 0.85)

    ax.text(5.5, 2.95, "One shared network, two objectives -- language ID is auxiliary and also\n"
                        "feeds the FiLM conditioning signal inside the emotion branch.",
             ha="center", fontsize=9, color="#4b5563", style="italic")
    plt.tight_layout()
    plt.savefig(OUT / "fig1_system_overview.png", dpi=200)
    plt.close()


# ══════════════════════════════════════════════════════════════════
# DIAGRAM 2 -- Feature extraction
# ══════════════════════════════════════════════════════════════════

def diagram_feature_extraction():
    fig, ax = new_fig(11, 5.3)
    box(ax, 1.4, 4.3, 2.0, 0.9, "Raw waveform\ny(t), 16 kHz, 3s\n(48,000 samples)", fc=AMBER, ec=AMBERE, fontsize=9.5)

    feats = [
        ("MFCC", "40 dims", GREEN, GREENE),
        ("Delta (Δ)", "40 dims", GREEN, GREENE),
        ("Delta² (Δ²)", "40 dims", GREEN, GREENE),
        ("Log Mel-\nspectrogram", "128 dims", BLUE, BLUEE),
        ("Pitch (f0,\npYIN)", "1 dim", BLUE, BLUEE),
        ("RMS energy", "1 dim", BLUE, BLUEE),
    ]
    n = len(feats)
    y0 = 4.9
    dy = 0.68
    x_feat = 4.6
    for i, (name, dim, fc, ec) in enumerate(feats):
        y = y0 - i * dy
        box(ax, x_feat, y, 1.9, 0.55, f"{name}\n({dim})", fc=fc, ec=ec, fontsize=8.7)
        harrow(ax, y, 1.4 + 1.0, x_feat - 0.95, lw=1.1)

    box(ax, 8.6, 3.0, 2.0, 1.1, "Stack + transpose\n→ (94 frames, 250 features)\nper 3-second clip",
        fc="#f3f4f6", ec="#111827", fontsize=9)
    for i in range(n):
        y = y0 - i * dy
        harrow(ax, y, x_feat + 0.95, 8.6 - 1.0, lw=0.9, color="#9ca3af")

    ax.text(5.5, 0.5, "Total = 40 + 40 + 40 + 128 + 1 + 1 = 250 features per frame, "
                        "94 frames per 3-second clip", ha="center", fontsize=9.5, color="#374151")
    plt.tight_layout()
    plt.savefig(OUT / "fig2_feature_extraction.png", dpi=200)
    plt.close()


# ══════════════════════════════════════════════════════════════════
# DIAGRAM 3 -- Full LACE-FiLM architecture (the main diagram)
# ══════════════════════════════════════════════════════════════════

def diagram_full_architecture():
    xc = 4.6       # main trunk x
    xle = 9.2      # language encoder branch x
    gap = 0.45
    top_margin = 0.6
    bottom_margin = 0.9

    input_h = 0.8
    steps = [
        ("CRNN Block 1\nConv1D(64,k=7) → BN → ReLU → MaxPool → Dropout", BLUE, BLUEE, 0.9),
        ("CRNN Block 2\nConv1D(128,k=5) → BN → ReLU → MaxPool → Dropout", BLUE, BLUEE, 0.9),
        ("FiLM ① :  F = γ₁(c)⊙F + β₁(c)", AMBER, AMBERE, 0.65),
        ("CRNN Block 3\nConv1D(256,k=3) → BN → ReLU → Dropout", BLUE, BLUEE, 0.9),
        ("+ Learned Positional Embedding", "#f3f4f6", "#111827", 0.55),
        ("Transformer Block × 2\nMulti-Head Self-Attention (8 heads) → Add&Norm → FFN → Add&Norm", BLUE, BLUEE, 1.05),
        ("FiLM ② :  F = γ₂(c)⊙F + β₂(c)", AMBER, AMBERE, 0.65),
        ("BiGRU × 2\nBidirectional GRU(128) → Bidirectional GRU(128)", BLUE, BLUEE, 0.9),
        ("FiLM ③ :  h = γ₃(c)⊙h + β₃(c)", AMBER, AMBERE, 0.65),
        ("Dense(256, ReLU) → Dropout → Dense(128, ReLU) → Dropout", BLUE, BLUEE, 0.75),
        ("Softmax(4 emotions)\nangry · happy · neutral · sad", GREEN, GREENE, 0.75),
    ]
    caption_h = 0.5

    # Total height needed, measured top-down, computed BEFORE drawing so the
    # figure/axis can be sized to fit exactly -- no hand-tuned guessing.
    total_h = (top_margin + input_h + gap
               + sum(h + gap for _, _, _, h in steps)
               + caption_h + bottom_margin)

    fig, ax = new_fig(11, total_h)

    cursor = total_h - top_margin  # y of the TOP of the next box to place
    cy = cursor - input_h / 2
    box(ax, xc, cy, 3.4, input_h, "Input features\n(94 frames × 250 dims)", fc=AMBER, ec=AMBERE)
    cursor -= (input_h + gap)
    prev_bottom = cy - input_h / 2   # bottom edge of the box just drawn

    # Language encoder branch, aligned near the top of the trunk
    yle = total_h - top_margin - input_h - gap - 0.425
    box(ax, xle, yle, 2.6, 0.85, "Language Encoder\n3×Conv1D + GlobalAvgPool", fc=GREEN, ec=GREENE, fontsize=9)
    harrow(ax, yle + 0.1, xc + 1.9, xle - 1.3, lw=1.2, color="#9ca3af")
    yle2 = yle - 1.0
    box(ax, xle, yle2, 2.6, 0.6, "c = language embedding\n+ LID softmax (aux. loss)", fc=GREEN, ec=GREENE, fontsize=8.5)
    varrow(ax, xle, yle - 0.43, yle2 + 0.3)

    film_ys = []
    for text, fc, ec, h in steps:
        cy = cursor - h / 2
        varrow(ax, xc, prev_bottom, cy + h / 2)
        box(ax, xc, cy, 5.6, h, text, fc=fc, ec=ec, fontsize=9.3)
        if text.startswith("FiLM"):
            film_ys.append(cy)
        cursor -= (h + gap)
        prev_bottom = cy - h / 2

    # connect language embedding to each FiLM box
    for fy in film_ys:
        a = FancyArrowPatch((xle - 1.3, yle2), (xc + 2.85, fy),
                             arrowstyle="-|>", mutation_scale=13, color=GREENE,
                             lw=1.3, linestyle=(0, (4, 2)),
                             connectionstyle="arc3,rad=0.15", zorder=1)
        ax.add_patch(a)

    ax.text(xc, bottom_margin / 2, "MHA-CRNN-BiGRU backbone (baseline) + FiLM language conditioning\n"
                                    "at 3 points = LACE-FiLM",
             ha="center", fontsize=9.5, color="#374151", style="italic")

    plt.tight_layout()
    plt.savefig(OUT / "fig3_full_architecture.png", dpi=200)
    plt.close()


# ══════════════════════════════════════════════════════════════════
# DIAGRAM 4 -- FiLM mechanism zoom-in
# ══════════════════════════════════════════════════════════════════

def diagram_film_mechanism():
    fig, ax = new_fig(10, 4.6)
    box(ax, 1.4, 3.4, 2.0, 0.8, "language embedding\nc ∈ ℝ¹²⁸", fc=GREEN, ec=GREENE, fontsize=9.5)
    box(ax, 4.2, 3.4, 2.2, 0.9, "FiLM Generator\nh = ReLU(W₁c+b₁)\n[γ;β] = W₂h+b₂", fc=AMBER, ec=AMBERE, fontsize=8.8)
    harrow(ax, 3.4, 1.4 + 1.0, 4.2 - 1.1)

    box(ax, 7.2, 3.4, 1.6, 0.75, "γ ∈ ℝ^d\nscale", fc=AMBER, ec=AMBERE, fontsize=9.5)
    box(ax, 7.2, 2.2, 1.6, 0.75, "β ∈ ℝ^d\nshift", fc=AMBER, ec=AMBERE, fontsize=9.5)
    harrow(ax, 3.55, 4.2 + 1.1, 7.2 - 0.8, color="#9ca3af", lw=1.1)
    harrow(ax, 3.25, 4.2 + 1.1, 7.2 - 0.8, color="#9ca3af", lw=1.1)

    box(ax, 1.4, 1.2, 2.0, 0.8, "feature map\nF ∈ ℝ^{T×d}", fc=BLUE, ec=BLUEE, fontsize=9.5)
    box(ax, 7.2, 0.5, 2.2, 0.85, "FiLM(F|c) =\nγ ⊙ F + β\n(elementwise, broadcast over T)", fc="#f3f4f6", ec="#111827", fontsize=8.8)

    a = FancyArrowPatch((1.4, 0.8), (7.2 - 1.1, 0.5), arrowstyle="-|>", mutation_scale=14,
                         color=BLUEE, lw=1.4, connectionstyle="arc3,rad=-0.2")
    ax.add_patch(a)
    a2 = FancyArrowPatch((7.2, 2.2 - 0.4), (7.2, 0.5 + 0.42), arrowstyle="-|>", mutation_scale=14, color=AMBERE, lw=1.4)
    ax.add_patch(a2)
    a3 = FancyArrowPatch((7.2, 3.4 - 0.4), (7.2 + 0.9, 0.5), arrowstyle="-|>", mutation_scale=14, color=AMBERE, lw=1.4,
                          connectionstyle="arc3,rad=0.3")
    ax.add_patch(a3)

    ax.text(5, 4.2, "γᵢ > 1 amplifies feature dim i (language finds it informative for emotion) — "
                     "γᵢ < 1 suppresses it — βᵢ shifts its activation baseline.",
             ha="center", fontsize=8.8, color="#4b5563", style="italic")
    plt.tight_layout()
    plt.savefig(OUT / "fig4_film_mechanism.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    diagram_system_overview()
    diagram_feature_extraction()
    diagram_full_architecture()
    diagram_film_mechanism()
    print("Diagrams written to", OUT)
