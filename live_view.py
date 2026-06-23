"""
Live view of a random agent on the env. Great for 'feel' of the dynamics.
Does NOT interfere with training.
"""
from env.textile_env import TextileEnv
from env.uniform_topology_gen import generate_uniform_topology
from viz.graph_viz import GraphVisualizer
import matplotlib.pyplot as plt


def main():
    env = TextileEnv(
        T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
        seed=42,
        topology_fn=generate_uniform_topology,
        topology_kwargs={
            "n_rows": 4,
            "n_cols": 5,
            "row_nodes_between": 3,
            "col_nodes_between": 2,
            "n_hotspots": 3,
        },
    )
    viz = GraphVisualizer(env)
    obs, _ = env.reset()
    for _ in range(500):
        action = env.action_space.sample()
        obs, r, term, trunc, info = env.step(action)
        viz.update(step=env.t, reward=r, info=info)
        if term or trunc:
            break
    input("Press Enter to close...")
    plt.close(viz.fig)


if __name__ == "__main__":
    main()
