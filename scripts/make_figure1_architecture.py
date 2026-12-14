#!/usr/bin/env python3
"""Generate Figure 1: NeSy-Verify System Architecture Diagram for ACL 2027.

Produces:
- paper_figures/figure1_system_architecture.pdf
- paper_figures/figure1_system_architecture.png
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("make_figure1")


def draw_box(ax, x, y, w, h, text, title="", color="#f0f4f8", border="#2b5c8f", text_color="#1a2530", fontsize=8.5, title_fontsize=10.0):
    """Draw a rounded fancy box with title and body text."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=color,
        edgecolor=border,
        linewidth=1.5,
        zorder=2
    )
    ax.add_patch(box)
    if title:
        ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top", fontsize=title_fontsize, fontweight="bold", color=border, zorder=3)
        ax.text(x + w / 2, y + (h - 0.05) / 2, text, ha="center", va="center", fontsize=fontsize, color=text_color, zorder=3, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=text_color, zorder=3, linespacing=1.25)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#4a5568", style="->", rad=0.0):
    """Draw a clean directional arrow with optional label."""
    connectionstyle = f"arc3,rad={rad}" if rad != 0 else "arc3"
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=1.5,
            connectionstyle=connectionstyle,
            shrinkA=3,
            shrinkB=3
        ),
        zorder=4
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.022, label, ha="center", va="bottom", fontsize=8, color="#2d3748", fontweight="semibold", zorder=5)


def make_figure1(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6.0), dpi=300)
    ax.set_xlim(-0.02, 1.42)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    # Title / Header Banner
    ax.text(0.70, 0.98, "NeSy-Verify: Image-Grounded Neuro-Symbolic Verification Pipeline", ha="center", va="top", fontsize=12.5, fontweight="bold", color="#1a365d")

    # 1. INPUT SECTION (Left)
    draw_box(ax, 0.00, 0.55, 0.22, 0.35, "Frontal/Lateral Chest X-Ray\nInput Radiograph $x \\in \\mathcal{X}$", title="Input Imaging", color="#e6fffa", border="#319795")
    draw_box(ax, 0.00, 0.10, 0.22, 0.38, "PromptMRG, LLaVA-Rad,\nMLRG, or Vision-T5\n\nDraft: \"Cardiomegaly...\nLungs are clear bilaterally.\"", title="Base Generator $\\mathcal{G}$", color="#ebf8ff", border="#3182ce")

    # Arrow from Input Radiograph to Generator
    draw_arrow(ax, 0.11, 0.55, 0.11, 0.48, label="Image $x$")

    # 2. EVIDENCE & PARSING SECTION (Middle-Left)
    draw_box(ax, 0.30, 0.55, 0.30, 0.35, "DenseNet-121 Feature Tower\n+ Out-of-Fold Temperature Scaling\n$\\hat{P}_{\\mathrm{vis}}(c \\mid x) = \\sigma(z_c(x)/T_c)$\nMacro-ECE: 5.45% $\\to$ 4.20%", title="Calibrated Visual Evidence", color="#f0fff4", border="#38a169")
    draw_box(ax, 0.30, 0.10, 0.30, 0.38, "RadGraph-XL Clinical Parser\nDecomposes draft $\\hat{y}$ into atomic claims:\n$c_k = (\\mathrm{anatomy}, \\mathrm{finding}, \\mathrm{polarity}, \\mathrm{side})$\ne.g., (Heart, Cardiomegaly, +1, Bilateral)", title="Syntactic Claim Extraction", color="#fffaf0", border="#dd6b20")

    # Connect Radiograph to Visual Tower
    draw_arrow(ax, 0.22, 0.72, 0.30, 0.72, label="Pixels")
    # Connect Draft Report to Claim Parser
    draw_arrow(ax, 0.22, 0.29, 0.30, 0.29, label="Draft $\\hat{y}$")

    # 3. SYMBOLIC KNOWLEDGE BASE & AXIOMS (Center)
    draw_box(ax, 0.68, 0.10, 0.36, 0.80, 
             "Axiom $\\mathcal{A}_1$: Polarity & Laterality Consistency\n"
             "• Resolves L/R clashes via BioViL-T spatial centroids ($x_{\\mathrm{center}}$)\n\n"
             "Axiom $\\mathcal{A}_2$: Normal-Scope Priority\n"
             "• Universal normal ('lungs clear') dominates local opacity unless $\\hat{P}_{\\mathrm{vis}} \\geq \\tau_{\\mathrm{high}}$\n\n"
             "Axiom $\\mathcal{A}_3$: Anatomical Admissibility\n"
             "• Valid anatomy-pathology edges via Chest ImaGenome\n\n"
             "Axiom $\\mathcal{A}_4$: Evidence Agreement & Omission Recovery\n"
             "• Excises assertions with $\\hat{P}_{\\mathrm{vis}} < \\tau_{\\mathrm{keep}}$\n"
             "• Restores confident unmentioned findings ($\\hat{P}_{\\mathrm{vis}} > \\tau_{\\mathrm{add}}$)",
             title="Report-Level First-Order Axioms ($\\mathcal{K}_{\\mathrm{logic}}$)", color="#faf5ff", border="#805ad5", fontsize=8.2, title_fontsize=9.8)

    # Connect Visual Tower and Parser to Axioms
    draw_arrow(ax, 0.60, 0.72, 0.68, 0.72, label="Calibrated $\\hat{P}_{\\mathrm{vis}}$")
    draw_arrow(ax, 0.60, 0.29, 0.68, 0.29, label="Claims $\\mathcal{C}(\\hat{y})$")

    # 4. DECISION & CONFORMAL ROUTING (Right)
    draw_box(ax, 1.12, 0.55, 0.28, 0.35, "Audited & Factual Report $y^*$\n\n• Hallucinations excised (-77.6% FCR)\n• GREEN clinical score: 45.2% $\\to$ 61.0%\n• 100% Diagnostic Recall Preserved", title="Verified Report (Safe)", color="#f0fff4", border="#2f855a")
    draw_box(ax, 1.12, 0.10, 0.28, 0.38, "Finite-Sample Guarantee ($R \\leq 0.10$)\nEmpirical Risk on ReXGradient: 0.082\n\nBorderline critical finding in\n$[\\tau_{\\mathrm{abstain}}, \\tau_{\\mathrm{keep}}]$\n$\\Rightarrow$ [ABSTAIN: RADIOLOGIST REVIEW]", title="Conformal Abstention (+CP)", color="#fff5f5", border="#e53e3e")

    # Arrows to Outputs
    draw_arrow(ax, 1.04, 0.65, 1.12, 0.65, label="High Confidence", color="#276749")
    draw_arrow(ax, 1.04, 0.35, 1.12, 0.35, label="Visual Ambiguity", color="#9b2c2c")

    out_pdf = out_dir / "figure1_system_architecture.pdf"
    out_png = out_dir / "figure1_system_architecture.png"
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.1)
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.1, dpi=300)
    plt.close()
    log.info("Saved Figure 1 to %s and %s", out_pdf, out_png)


if __name__ == "__main__":
    out_dir = Path("paper_figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure1(out_dir)
