"""
Textile factory environment (Algorithm 1: State Transitions).
Gymnasium-compatible; agent traverses a graph, cleaning dust at the current node.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from env.topology_gen import generate_topology


class TextileEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        T=1440,              # cycle length (minutes in a day)
        max_steps=1440,      # one full cycle per episode
        beta=0.05,           # risk coefficient in reward
        alpha_ema=0.15,      # EMA learning rate for lambda_hat
        peak_weight=0.0,     # extra penalty on peak exposure risk
        seed=None,
        topology_kwargs=None,
        topology_fn=None,
    ):
        super().__init__()
        topology_kwargs = topology_kwargs or {}
        topology_fn = topology_fn or generate_topology
        self.G, self.node_list, self.pos = topology_fn(T=T, seed=seed, **topology_kwargs)
        self.N = len(self.node_list)
        self.T = T
        self.max_steps = max_steps
        self.beta = beta
        self.alpha_ema = alpha_ema
        self.peak_weight = peak_weight
        self.rng = np.random.default_rng(seed)

        # Precompute adjacency as list of neighbor indices per node
        self.neighbors = [
            [self.node_list.index(n) for n in self.G.neighbors(self.node_list[i])]
            for i in range(self.N)
        ]
        # Max degree for action space padding (STAY + up to max_deg moves)
        self.max_deg = max(len(nbs) for nbs in self.neighbors)
        self.action_space: spaces.Discrete = spaces.Discrete(self.max_deg + 1)  # 0 = stay/clean, 1..k = move to neighbor

        # lambda_true(i, t): (N, T)
        self.lambda_true = np.stack(
            [self.G.nodes[nid]["lambda_true"] for nid in self.node_list], axis=0
        )

        # Observation: for each action candidate (stay + up to max_deg neighbors),
        # provide [D, E, lambda_hat_now, lambda_hat_lookahead_30min, valid_flag],
        # plus 6 global context features.
        obs_dim = (self.max_deg + 1) * 5 + 6
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._reset_internal()

    def _reset_internal(self):
        self.D = np.zeros(self.N, dtype=np.float32)          # instantaneous dust
        self.E = np.zeros(self.N, dtype=np.float32)          # integrated exposure
        self.lambda_hat = np.zeros((self.N, self.T), dtype=np.float32)  # phase-locked estimate
        self.D_prev = np.zeros(self.N, dtype=np.float32)
        self.t = 0
        self.agent = self.rng.integers(0, self.N)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_internal()
        return self._obs(), {}

    def _obs(self):
        """
        Structured observation focused on the local decision:
        For each possible action (stay + up to max_deg neighbors), provide:
            [D, E, lambda_hat_now, lambda_hat_lookahead_30min, valid_flag]
        Plus global context.
        """
        t_mod = self.t % self.T
        lookahead_horizon = 30  # minutes

        # Precompute lookahead lambda_hat (sum over next 30 minutes)
        lookahead_idx = [(t_mod + k) % self.T for k in range(lookahead_horizon)]
        lam_lookahead = self.lambda_hat[:, lookahead_idx].sum(axis=1)  # (N,)

        # Candidate nodes: [current_node (stay), neighbor_1, ..., neighbor_max_deg]
        action_features = []
        nbrs = self.neighbors[self.agent]

        # Action 0: stay at current node
        cur = self.agent
        action_features.extend([
            self.D[cur],
            self.E[cur],
            self.lambda_hat[cur, t_mod],
            lam_lookahead[cur],
            1.0,  # always valid
        ])

        # Actions 1..max_deg: move to k-th neighbor (or padding if doesn't exist)
        for k in range(self.max_deg):
            if k < len(nbrs):
                nb = nbrs[k]
                action_features.extend([
                    self.D[nb],
                    self.E[nb],
                    self.lambda_hat[nb, t_mod],
                    lam_lookahead[nb],
                    1.0,  # valid
                ])
            else:
                # Padding for invalid action (masked anyway)
                action_features.extend([0.0, 0.0, 0.0, 0.0, 0.0])  # valid=0

        # Global context
        global_features = [
            float(np.sin(2 * np.pi * t_mod / self.T)),
            float(np.cos(2 * np.pi * t_mod / self.T)),
            float(self.E.max()),
            float(self.E.mean()),
            float(self.D.max()),
            float((self.E > 5.0).sum()),  # urgency count
        ]

        obs = np.array(action_features + global_features, dtype=np.float32)
        return obs

    def step(self, action):
        t_mod = self.t % self.T

        # --- 1. Move agent (action 0 = stay; 1..k = move to k-th neighbor) ---
        if action > 0 and action - 1 < len(self.neighbors[self.agent]):
            self.agent = self.neighbors[self.agent][action - 1]

        # --- 2. Dust dynamics (Algorithm 1) ---
        lam_t = self.lambda_true[:, t_mod]
        # Stochastic generation (small noise around true rate)
        lam_noisy = np.maximum(0.0, lam_t * self.rng.uniform(0.9, 1.1, size=self.N))

        D_new = self.D + lam_noisy
        E_new = self.E + self.D  # exposure integrates previous dust

        # Cleaning: visited node resets both
        D_new[self.agent] = 0.0
        E_new[self.agent] = 0.0

        # --- 3. EMA predictor update (Algorithm 2) ---
        delta_D = np.maximum(0.0, D_new - self.D_prev)
        self.lambda_hat[:, t_mod] = (
            (1 - self.alpha_ema) * self.lambda_hat[:, t_mod]
            + self.alpha_ema * delta_D
        )

        # --- 4. Reward (risk-based) ---
        mean_risk = float(np.mean(1.0 - np.exp(-self.beta * E_new)))
        peak_risk = float(1.0 - np.exp(-self.beta * np.max(E_new)))
        reward = -(mean_risk + self.peak_weight * peak_risk)


        # --- 5. Advance ---
        self.D_prev = self.D.copy()
        self.D = D_new
        self.E = E_new
        self.t += 1

        terminated = False
        truncated = self.t >= self.max_steps
        info = {
            "mean_risk": float(np.mean(1.0 - np.exp(-self.beta * self.E))),
            "peak_risk": float(1.0 - np.exp(-self.beta * np.max(self.E))),
            "peak_exposure": float(np.max(self.E)),
            "t_mod": t_mod,
        }
        return self._obs(), reward, terminated, truncated, info

    def action_masks(self):
        """Returns a boolean array of valid actions for MaskablePPO."""
        mask = np.zeros(self.max_deg + 1, dtype=bool)
        mask[0] = True  # stay/clean is always valid
        n_nbrs = len(self.neighbors[self.agent])
        for k in range(n_nbrs):
            mask[k + 1] = True
        return mask

    def render(self):
        print(f"t={self.t} agent={self.agent} meanD={self.D.mean():.3f} meanE={self.E.mean():.3f}")
