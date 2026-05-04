"""
Standalone environment visualizer — view the factory graph without training.
Uses the same seed as train.py (42) so you see the exact same topology
that PPO is training on.
"""
import argparse
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from env.textile_env import TextileEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42,
                        help="Topology seed (match train.py seed)")
    parser.add_argument("--rollout", type=int, default=0,
                        help="Run N random steps before showing (0 = just show map)")
    parser.add_argument("--save", type=str, default=None,
                        help="Save to file instead of showing (e.g. map.png)")
    args = parser.parse_args()

    env = TextileEnv(
        T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
        seed=args.seed,
        topology_kwargs={"n_rows": 4, "n_cols": 5, "n_hotspots": 3},
    )
    obs, _ = env.reset()
    print(f"Env loaded. N={env.N} nodes, {env.G.number_of_edges()} edges")
    print(f"Max degree: {env.max_deg}, action_dim: {env.action_space.n}")

    # Optional rollout to populate D/E/lambda_hat with non-zero values
    for _ in range(args.rollout):
        obs, r, term, trunc, info = env.step(env.action_space.sample())

    # --- Build figure ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"Textile Factory Snapshot  (seed={args.seed}, t={env.t})",
        fontsize=14, fontweight="bold"
    )

    # Panel 1: Graph topology (just the structure)
    ax = axes[0, 0]
    node_colors = ["red" if env.G.nodes[n]["kind"] == "intersection" else "skyblue"
                   for n in env.node_list]
    nx.draw(env.G, env.pos, ax=ax, node_color=node_colors,
            node_size=60, with_labels=False, edge_color="gray")
    ax.set_title(f"Topology  ({env.N} nodes, {env.G.number_of_edges()} edges)\n"
                 "Red = intersections, Blue = corridors")
    agent_xy = env.pos[env.node_list[env.agent]]
    ax.scatter(*agent_xy, s=300, c="lime", marker="*",
               zorder=5, edgecolors="black", linewidths=1.5,
               label=f"Agent @ node {env.agent}")
    ax.legend(loc="upper right")

    # Panel 2: True dust generation rate (time-averaged)
    ax = axes[0, 1]
    lam_mean = env.lambda_true.mean(axis=1)  # avg over time
    nx.draw(env.G, env.pos, ax=ax, node_color=lam_mean,
            cmap="hot", node_size=60, with_labels=False,
            edge_color="lightgray",
            vmin=0, vmax=float(lam_mean.max()))
    ax.set_title(f"TRUE λ (time-averaged)\nmax={lam_mean.max():.5f}, "
                 f"hotspots visible as bright spots")

    # Panel 3: Current dust D (if rollout > 0)
    ax = axes[1, 0]
    nx.draw(env.G, env.pos, ax=ax, node_color=env.D,
            cmap="YlOrRd", node_size=60, with_labels=False,
            edge_color="lightgray",
            vmin=0, vmax=max(0.01, float(env.D.max())))
    ax.set_title(f"Current D  (after {args.rollout} steps)\nmean={env.D.mean():.4f}")

    # Panel 4: Current λ̂ estimate
    ax = axes[1, 1]
    t_mod = env.t % env.T
    lam_hat_now = env.lambda_hat[:, t_mod]
    nx.draw(env.G, env.pos, ax=ax, node_color=lam_hat_now,
            cmap="Purples", node_size=60, with_labels=False,
            edge_color="lightgray",
            vmin=0, vmax=max(1e-4, float(lam_hat_now.max())))
    ax.set_title(f"λ̂ estimate @ t_mod={t_mod}\n"
                 f"nonzero entries: {(env.lambda_hat > 1e-6).sum()}")

    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=120, bbox_inches="tight")
        print(f"Saved to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
