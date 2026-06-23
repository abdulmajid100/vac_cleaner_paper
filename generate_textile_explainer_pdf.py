"""Generate a PDF explanation of `env/textile_env.py` and `env/topology_gen.py`."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, Rectangle


TITLE = "Textile Environment and Topology Generator"
DEFAULT_OUTPUT = Path("textile_env_topology_explainer.pdf")


def wrap_lines(text: str, width: int = 95):
    lines: list[str] = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
        else:
            lines.extend(textwrap.wrap(para, width=width, break_long_words=False, replace_whitespace=False))
    return lines


def add_text_page(pdf: PdfPages, title: str, sections: list[tuple[str, str]], footer: str | None = None):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")

    y = 0.96
    fig.text(0.06, y, title, fontsize=20, fontweight="bold", ha="left", va="top")
    y -= 0.045
    fig.text(0.06, y, "A concise technical explainer", fontsize=10, color="dimgray", ha="left", va="top")
    y -= 0.04

    for heading, body in sections:
        fig.text(0.06, y, heading, fontsize=13, fontweight="bold", ha="left", va="top")
        y -= 0.026
        for line in wrap_lines(body, width=97):
            fig.text(0.07, y, line, fontsize=10.2, ha="left", va="top")
            y -= 0.017
        y -= 0.012

    if footer:
        fig.text(0.06, 0.03, footer, fontsize=8.5, color="dimgray", ha="left", va="bottom")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_flow_page(pdf: PdfPages):
    fig = plt.figure(figsize=(11.0, 8.5))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(0.05, 0.95, "How the pieces fit together", fontsize=20, fontweight="bold", ha="left", va="top")

    boxes = {
        "topology": (0.06, 0.68, 0.25, 0.16, "generate_topology()\n- Builds graph G\n- Adds corridor chains\n- Creates lambda_true time series"),
        "env": (0.38, 0.68, 0.24, 0.16, "TextileEnv\n- Loads graph and rates\n- Tracks agent, dust, exposure\n- Computes reward"),
        "agent": (0.70, 0.68, 0.24, 0.16, "RL policy\n- Observes local action features\n- Chooses stay / move action\n- Learns to reduce risk"),
        "data": (0.22, 0.35, 0.56, 0.15, "Data flow\nTopology -> hidden dust patterns -> step dynamics -> observation/reward -> policy update"),
    }

    for _, (x, y, w, h, label) in boxes.items():
        rect = Rectangle((x, y), w, h, linewidth=1.5, edgecolor="#2f5597", facecolor="#eaf2ff")
        ax.add_patch(rect)
        fig.text(x + 0.02, y + h - 0.03, label, fontsize=11, ha="left", va="top")

    arrows = [
        ((0.31, 0.76), (0.38, 0.76)),
        ((0.62, 0.76), (0.70, 0.76)),
        ((0.82, 0.68), (0.50, 0.50)),
        ((0.18, 0.68), (0.50, 0.50)),
    ]
    for start, end in arrows:
        arrow = FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=15, linewidth=1.3, color="#444444")
        ax.add_patch(arrow)

    explanation = (
        "The topology generator defines the world the agent will move through. "
        "The environment consumes that graph and simulates time-varying dust. "
        "The policy then receives an action-centered observation and chooses where to move next."
    )
    fig.text(0.06, 0.18, "Summary", fontsize=14, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.145, textwrap.fill(explanation, width=110), fontsize=11, ha="left", va="top")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_pdf(output_path: Path):
    sections_page1 = [
        (
            "What this project models",
            "The code simulates a textile factory as a graph of intersections and corridors. A cleaning agent moves through that graph, cleans the node it occupies, and tries to keep accumulated dust exposure low across the factory.",
        ),
        (
            "Two core files",
            "`env/topology_gen.py` builds the graph and the hidden dust-rate signal. `env/textile_env.py` wraps that graph in a Gymnasium environment with observations, actions, reward, and episode logic.",
        ),
        (
            "High-level objective",
            "The agent is not just trying to visit nodes; it is trying to reduce risk. The reward is based on exposure, so the learned policy should prefer routes that clean urgent areas before dust accumulates too much.",
        ),
    ]

    sections_page2 = [
        (
            "Graph construction",
            "The generator creates a grid of intersection nodes, then connects them with horizontal and vertical corridor chains. Intermediate corridor nodes are inserted between intersections so movement follows a factory-like walkway structure rather than a simple lattice.",
        ),
        (
            "Returned outputs",
            "`generate_topology()` returns three things: the NetworkX graph `G`, an ordered `node_list` for stable indexing, and `pos` coordinates for visualization.",
        ),
        (
            "Hidden dust process",
            "Each node receives a time series `lambda_true(node, t)`. This begins as a small baseline rate and then gets boosted by a few randomly placed Gaussian hotspots. Hotspots peak at random times, spread to nearby nodes, and decay with both temporal and spatial distance.",
        ),
        (
            "Why this matters",
            "This means the environment contains structure the agent can potentially learn: some regions are consistently dirtier, and some become temporarily dirty because of hotspot bursts.",
        ),
    ]

    sections_page3 = [
        (
            "State variables",
            "The environment tracks `D` for current dust, `E` for accumulated exposure, `lambda_hat` for the learned dust-rate estimate, `D_prev` for predictor updates, and the agent’s current node and time step.",
        ),
        (
            "Action space",
            "Action `0` means stay and clean the current node. Actions `1..k` mean move to the current node’s neighbors. A boolean action mask hides invalid neighbor slots when a node has fewer neighbors than the maximum degree.",
        ),
        (
            "Step dynamics",
            "At each step the agent may move first. Then the environment samples noisy dust generation from `lambda_true`, updates dust and exposure, and finally resets the visited node’s dust and exposure to zero because it has been cleaned.",
        ),
        (
            "Learning signal",
            "The internal estimate `lambda_hat` is updated with an exponential moving average over dust changes for the current time phase. This lets the environment track recurring time-of-day patterns without directly exposing the true dust process to the policy.",
        ),
    ]

    sections_page4 = [
        (
            "Reward",
            "The reward is negative risk: `-mean(1 - exp(-beta * E))`. If exposure rises, reward becomes worse. This encourages the policy to prevent dust from accumulating across the map.",
        ),
        (
            "Observation structure",
            "The observation is action-centered. For the current node and each possible neighbor slot, it includes dust, exposure, the current phase estimate, a 30-minute lookahead sum, and a validity flag. It also includes global time and exposure summaries.",
        ),
        (
            "Episode behavior",
            "Episodes do not end naturally; they truncate after `max_steps`. The agent starts at a random node on reset.",
        ),
        (
            "Practical interpretation",
            "In plain language: the generator defines where dirt tends to appear, the environment simulates how dirt builds up and gets cleaned, and the RL agent learns where to go next to keep the factory safe.",
        ),
    ]

    with PdfPages(output_path) as pdf:
        add_text_page(pdf, TITLE, sections_page1, footer="Generated from the current workspace source files.")
        add_text_page(pdf, "Topology generation", sections_page2, footer="File focus: env/topology_gen.py")
        add_text_page(pdf, "Textile environment mechanics", sections_page3, footer="File focus: env/textile_env.py")
        add_text_page(pdf, "Reward, observation, and usage", sections_page4, footer="Generated summary for quick reading.")
        add_flow_page(pdf)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    build_pdf(out)
    print(f"Wrote PDF to: {out.resolve()}")


