"""
Graph-based visualizer adapted from the user's original Visualizer class.
Shows dust D, exposure E, and lambda_hat on the factory graph.
"""
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class GraphVisualizer:
    def __init__(self, env):
        self.env = env
        self.fig, self.axes = plt.subplots(1, 3, figsize=(18, 6))
        self.fig.suptitle("Textile Factory — Proactive Cleaning")
        plt.ion()
        plt.show()

    def update(self, step=None, reward=None, info=None):
        env = self.env
        for ax in self.axes:
            ax.clear()

        # Panel 1: instantaneous dust D
        nc = env.D
        nx.draw(env.G, env.pos, ax=self.axes[0], node_color=nc,
                cmap="YlOrRd", node_size=60, with_labels=False,
                vmin=0, vmax=max(0.01, float(nc.max())))
        self.axes[0].set_title(f"Instantaneous Dust D  (t={env.t})")
        agent_xy = env.pos[env.node_list[env.agent]]
        self.axes[0].scatter(*agent_xy, s=250, c="blue", marker="*", zorder=5)

        # Panel 2: integrated exposure E
        nc = env.E
        nx.draw(env.G, env.pos, ax=self.axes[1], node_color=nc,
                cmap="Reds", node_size=60, with_labels=False,
                vmin=0, vmax=max(0.01, float(nc.max())))
        self.axes[1].set_title(f"Integrated Exposure E  (peak={float(nc.max()):.2f})")

        # Panel 3: lambda_hat at current t_mod
        t_mod = env.t % env.T
        nc = env.lambda_hat[:, t_mod]
        nx.draw(env.G, env.pos, ax=self.axes[2], node_color=nc,
                cmap="Purples", node_size=60, with_labels=False,
                vmin=0, vmax=max(1e-4, float(nc.max())))
        self.axes[2].set_title(f"λ̂ estimate @ t_mod={t_mod}")

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)
