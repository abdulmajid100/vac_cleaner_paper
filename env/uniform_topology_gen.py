"""
Uniform factory topology generator.

This keeps the same overall project structure as `env/topology_gen.py`, but makes
all horizontal corridor sections use the same number of intermediate nodes and
all vertical corridor sections use the same number of intermediate nodes.
The horizontal and vertical counts can still be different from each other.
"""
from __future__ import annotations

import numpy as np
import networkx as nx


def generate_uniform_topology(
    n_rows=4,
    n_cols=5,
    row_nodes_between=8,
    col_nodes_between=5,
    n_hotspots=3,
    hotspot_sigma=2.0,
    hotspot_amplitude=0.008,
    base_rate_range=(0.001, 0.003),
    T=1440,
    seed=None,
):
    """
    Build a factory topology with fixed corridor lengths.

    Args:
        n_rows: number of intersection rows.
        n_cols: number of intersection columns.
        row_nodes_between: number of corridor nodes inserted between each
            left/right pair of intersections.
        col_nodes_between: number of corridor nodes inserted between each
            top/bottom pair of intersections.
        n_hotspots: number of Gaussian dust hotspots.
        hotspot_sigma: spatial spread parameter for hotspots.
        hotspot_amplitude: peak amplitude for hotspot bursts.
        base_rate_range: uniform range for per-node baseline dust rate.
        T: cycle length (minutes).
        seed: RNG seed.

    Returns:
        G: networkx.Graph with node attribute `lambda_true` of shape (T,)
        node_list: ordered list of node ids
        pos: dict {node_id: (x, y)} for visualization
    """
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    pos = {}
    node_id = 0

    def add_uniform_chain(start, end, n_between):
        """Add a chain with exactly `n_between` corridor nodes."""
        nonlocal node_id
        prev = start
        x0, y0 = pos[start]
        x1, y1 = pos[end]
        total_segments = n_between + 1
        for k in range(1, n_between + 1):
            t = k / total_segments
            pos[node_id] = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            G.add_node(node_id, kind="corridor")
            G.add_edge(prev, node_id)
            prev = node_id
            node_id += 1
        G.add_edge(prev, end)

    # --- Build intersection grid ---
    intersections = [[0] * n_cols for _ in range(n_rows)]
    for r in range(n_rows):
        for c in range(n_cols):
            intersections[r][c] = node_id
            pos[node_id] = (c * 10.0, -r * 10.0)
            G.add_node(node_id, kind="intersection")
            node_id += 1

    # --- Horizontal corridors ---
    for r in range(n_rows):
        for c in range(n_cols - 1):
            add_uniform_chain(intersections[r][c], intersections[r][c + 1], row_nodes_between)

    # --- Vertical corridors ---
    for c in range(n_cols):
        for r in range(n_rows - 1):
            add_uniform_chain(intersections[r][c], intersections[r + 1][c], col_nodes_between)

    node_list = list(G.nodes())
    N = len(node_list)

    # --- Time-varying true dust rate ---
    base = rng.uniform(*base_rate_range, size=N)
    lambda_true = np.tile(base[:, None], (1, T))

    for _ in range(n_hotspots):
        hotspot_node_idx = rng.integers(0, N)
        peak_time = rng.integers(0, T)
        t_axis = np.arange(T)
        temporal = hotspot_amplitude * np.exp(
            -0.5 * ((t_axis - peak_time) / (hotspot_sigma * 30)) ** 2
        )
        src = node_list[hotspot_node_idx]
        lengths = nx.single_source_shortest_path_length(G, src, cutoff=4)
        for tgt, dist in lengths.items():
            tgt_idx = node_list.index(tgt)
            spatial_weight = np.exp(-0.5 * (dist / hotspot_sigma) ** 2)
            lambda_true[tgt_idx] += spatial_weight * temporal

    for i, nid in enumerate(node_list):
        G.nodes[nid]["lambda_true"] = lambda_true[i]

    return G, node_list, pos


