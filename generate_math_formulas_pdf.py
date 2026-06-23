"""Generate a PDF of the math formulas used in the textile-factory project."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle


TITLE = "Math Formulas Used in the Textile Factory Project"
DEFAULT_OUTPUT = Path("textile_project_math_formulas.pdf")


def wrap(text: str, width: int = 96) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
        else:
            lines.extend(textwrap.wrap(para, width=width, break_long_words=False, replace_whitespace=False))
    return lines


def add_header(fig, title: str, subtitle: str | None = None):
    fig.text(0.05, 0.965, title, fontsize=20, fontweight="bold", ha="left", va="top")
    if subtitle:
        fig.text(0.05, 0.928, subtitle, fontsize=10.5, color="dimgray", ha="left", va="top")


def add_text_block(fig, x: float, y: float, lines: list[str], line_height: float = 0.018, fs: float = 10.5):
    cur_y = y
    for line in lines:
        fig.text(x, cur_y, line, fontsize=fs, ha="left", va="top")
        cur_y -= line_height
    return cur_y


def formula_box(ax, x: float, y: float, w: float, h: float, formula: str, label: str):
    rect = Rectangle((x, y), w, h, linewidth=1.2, edgecolor="#2f5597", facecolor="#f7fbff")
    ax.add_patch(rect)
    ax.text(x + 0.015, y + h - 0.03, label, fontsize=12, fontweight="bold", ha="left", va="top")
    ax.text(x + 0.015, y + h - 0.085, formula, fontsize=12.2, ha="left", va="top")


def page_overview(pdf: PdfPages):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")
    add_header(fig, TITLE, "A compact reference for the equations implemented in `env/`, `predictor/`, and training setup.")

    y = 0.88
    sections = [
        (
            "Scope",
            "This PDF summarizes the formulas directly present in the codebase: graph construction, dust dynamics, exposure accumulation, phase-locked EMA prediction, reward shaping, and the PPO training wrapper.",
        ),
        (
            "Symbols",
            "i = node index, t = minute index, t_mod = t mod T, D = dust, E = exposure, λ_true = hidden dust rate, λ_hat = estimated rate, α = EMA rate, β = risk coefficient.",
        ),
        (
            "Interpretation",
            "The project models a factory as a graph. Dust appears over time, spreads in a structured way, gets cleaned when the agent visits a node, and the policy learns to reduce risk.",
        ),
    ]
    for heading, body in sections:
        fig.text(0.05, y, heading, fontsize=13.5, fontweight="bold", ha="left", va="top")
        y -= 0.027
        y = add_text_block(fig, 0.06, y, wrap(body), line_height=0.0175, fs=10.4)
        y -= 0.02

    fig.text(0.05, 0.10, "The next pages list the actual equations in code order.", fontsize=10.5, color="dimgray", ha="left")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_topology(pdf: PdfPages):
    fig = plt.figure(figsize=(11.0, 8.5))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    add_header(fig, "1) Topology-generation formulas", "From `env/topology_gen.py`.")

    formula_box(ax, 0.05, 0.72, 0.42, 0.17, r"Intersection position:  p(r,c) = (10c, -10r)", "Grid placement")
    formula_box(ax, 0.53, 0.72, 0.42, 0.17, r"Corridor interpolation:  x_k = x_0 + (k/chain_len)(x_1 - x_0)", "Corridor nodes")
    formula_box(ax, 0.05, 0.46, 0.42, 0.18, r"Baseline dust rate:  \lambda_{base,i} \sim U(a,b)", "Per-node baseline")
    formula_box(ax, 0.53, 0.46, 0.42, 0.18, r"Temporal hotspot:  h(t) = A\,exp[-\tfrac12((t-t_0)/(\sigma\cdot30))^2]", "Gaussian burst")
    formula_box(ax, 0.05, 0.19, 0.90, 0.20, r"Spatial spread:  \lambda_i(t) = \lambda_{base,i} + \sum_j exp[-\tfrac12(d_{ij}/\sigma)^2]\,h_j(t)", "Distance-decayed hotspot influence")

    notes = [
        "• `p(r,c)` places intersections on a regular grid.",
        "• Corridor nodes are inserted linearly between intersections.",
        "• Hotspots add time-local bursts and spread to nearby nodes using graph distance `d_{ij}`.",
    ]
    add_text_block(fig, 0.06, 0.14, notes, line_height=0.034, fs=10.4)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_environment(pdf: PdfPages):
    fig = plt.figure(figsize=(11.0, 8.5))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    add_header(fig, "2) Environment state-transition formulas", "From `env/textile_env.py`.")

    formula_box(ax, 0.05, 0.74, 0.42, 0.15, r"Dust update:  D^{new} = D + \tilde{\lambda}(t)", "Dust accumulation")
    formula_box(ax, 0.53, 0.74, 0.42, 0.15, r"Noisy rate:  \tilde{\lambda}_i(t) = \max(0,\lambda_i(t)\,u_i),\;u_i\sim U(0.9,1.1)", "Rate noise")
    formula_box(ax, 0.05, 0.52, 0.42, 0.16, r"Exposure update:  E^{new} = E + D", "Exposure accumulation")
    formula_box(ax, 0.53, 0.52, 0.42, 0.16, r"Cleaning reset:  D^{new}_{a}=0,\;E^{new}_{a}=0", "Visited node reset")
    formula_box(ax, 0.05, 0.28, 0.42, 0.16, r"EMA update:  \hat\lambda_{:,t} \leftarrow (1-\alpha)\hat\lambda_{:,t} + \alpha\,\max(0,\Delta D)", "Phase-locked predictor")
    formula_box(ax, 0.53, 0.28, 0.42, 0.16, r"Lookahead sum:  \text{pred}(t,h)=\sum_{k=0}^{h-1}\hat\lambda_{:, (t+k)\bmod T}", "Future dust estimate")

    fig.text(0.05, 0.14, r"Reward:  r = -\frac1N\sum_i \left(1-e^{-\beta E_i^{new}}\right)", fontsize=13, ha="left", va="top")
    fig.text(0.05, 0.095, "Meaning: higher exposure makes the reward more negative, so the policy is pushed to reduce factory risk.", fontsize=10.5, ha="left", va="top")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_predictor_and_training(pdf: PdfPages):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")
    add_header(fig, "3) Predictor and training formulas", "From `predictor/ema.py` and `agents/ppo_agent.py`.")

    y = 0.86
    blocks = [
        (
            "Predictor update",
            r"\hat\lambda_{i,t} \leftarrow (1-\alpha)\hat\lambda_{i,t} + \alpha\,\Delta D_i^+",
            r"Here `\Delta D^+ = max(0, \Delta D)`. The code uses a phase-locked EMA so each minute-of-day keeps its own estimate.",
        ),
        (
            "Predictor horizon",
            r"\hat D_{i}(t,h) = \sum_{k=0}^{h-1} \hat\lambda_{i,(t+k)\bmod T}",
            "The `predict()` method returns cumulative dust over the next `horizon` steps by summing the stored rate estimates.",
        ),
        (
            "Action masking",
            r"m(a) \in \{0,1\},\quad \sum_a m(a) > 0",
            "Only valid stay/move actions are exposed to the policy. Invalid neighbor slots are masked out before sampling.",
        ),
        (
            "PPO loss (standard background formula)",
            r"L^{clip}(\theta)=\mathbb{E}[\min(r_t(\theta)A_t,\;\mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t)]",
            "This project uses `MaskablePPO`, so the training algorithm is the usual clipped PPO objective with masked actions, plus advantage estimation and normalization from Stable-Baselines3.",
        ),
    ]

    for heading, formula, desc in blocks:
        fig.text(0.06, y, heading, fontsize=12.8, fontweight="bold", ha="left", va="top")
        y -= 0.03
        fig.text(0.08, y, formula, fontsize=12.2, ha="left", va="top")
        y -= 0.045
        y = add_text_block(fig, 0.08, y, wrap(desc, 88), line_height=0.0175, fs=10.2)
        y -= 0.03

    fig.text(0.06, 0.08, "If you only need the equations implemented directly in the code, the first two pages are the core reference.", fontsize=9.8, color="dimgray", ha="left")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_pdf(output: Path):
    with PdfPages(output) as pdf:
        page_overview(pdf)
        page_topology(pdf)
        page_environment(pdf)
        page_predictor_and_training(pdf)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    build_pdf(out)
    print(f"Wrote PDF to: {out.resolve()}")


