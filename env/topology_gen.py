"""
Algorithm 4: Stochastic Topology Generation for Textile Factory
Generates a graph G = (V, E) with row/column corridors, intersections,
and Gaussian dust burst hotspots.
"""
import numpy as np
import networkx as nx


def generate_topology(
    n_rows=4,
    n_cols=5,
    row_length_range=(6, 12),
    col_length_range=(4, 8),
    n_hotspots=3,
    hotspot_sigma=2.0,
    hotspot_amplitude=0.008,
    base_rate_range=(0.001, 0.003),
    T=1440,
    seed=None,
):
    """
    Build a factory topology as a networkx graph.

    Returns:
        G: networkx.Graph with node attribute 'lambda_true' of shape (T,)
           representing the time-varying TRUE dust generation rate per node.
        node_list: ordered list of node ids (for indexing)
        pos: dict {node_id: (x, y)} for visualization
    """
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    pos = {}
    node_id = 0

    # --- Build intersection grid ---
    # intersections[r][c] = node_id of intersection at row r, col c
    intersections = [[None] * n_cols for _ in range(n_rows)]
    for r in range(n_rows):
        for c in range(n_cols):
            intersections[r][c] = node_id
            pos[node_id] = (c * 10.0, -r * 10.0)
            G.add_node(node_id, kind="intersection")
            node_id += 1

    # --- Row chains (horizontal corridors) ---
    for r in range(n_rows):
        for c in range(n_cols - 1):
            chain_len = rng.integers(*row_length_range)
            prev = intersections[r][c]
            x0, y0 = pos[prev]
            x1, y1 = pos[intersections[r][c + 1]]
            for k in range(1, chain_len):
                t = k / chain_len
                pos[node_id] = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                G.add_node(node_id, kind="corridor")
                G.add_edge(prev, node_id)
                prev = node_id
                node_id += 1
            G.add_edge(prev, intersections[r][c + 1])

    # --- Column chains (vertical corridors) ---
    for c in range(n_cols):
        for r in range(n_rows - 1):
            chain_len = rng.integers(*col_length_range)
            prev = intersections[r][c]
            x0, y0 = pos[prev]
            x1, y1 = pos[intersections[r + 1][c]]
            for k in range(1, chain_len):
                t = k / chain_len
                pos[node_id] = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                G.add_node(node_id, kind="corridor")
                G.add_edge(prev, node_id)
                prev = node_id
                node_id += 1
            G.add_edge(prev, intersections[r + 1][c])

    node_list = list(G.nodes())
    N = len(node_list)

    # --- Build time-varying lambda_true(i, t) ---
    # Baseline rate per node
    base = rng.uniform(*base_rate_range, size=N)

    # Gaussian hotspots in time (temporal bursts) at random nodes
    lambda_true = np.tile(base[:, None], (1, T))  # (N, T)
    for _ in range(n_hotspots):
        hotspot_node_idx = rng.integers(0, N)
        peak_time = rng.integers(0, T)
        # Temporal Gaussian burst
        t_axis = np.arange(T)
        temporal = hotspot_amplitude * np.exp(
            -0.5 * ((t_axis - peak_time) / (hotspot_sigma * 30)) ** 2
        )
        # Spatial spread: affect neighbors with decaying weight
        src = node_list[hotspot_node_idx]
        lengths = nx.single_source_shortest_path_length(G, src, cutoff=4)
        for tgt, dist in lengths.items():
            tgt_idx = node_list.index(tgt)
            spatial_weight = np.exp(-0.5 * (dist / hotspot_sigma) ** 2)
            lambda_true[tgt_idx] += spatial_weight * temporal

    # Store per-node true rates
    for i, nid in enumerate(node_list):
        G.nodes[nid]["lambda_true"] = lambda_true[i]

    return G, node_list, pos
