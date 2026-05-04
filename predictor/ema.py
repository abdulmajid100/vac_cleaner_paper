"""
Algorithm 2: Phase-locked Exponential Moving Average predictor.
Estimates lambda_hat[i, t_mod] online from observed dust increments.
"""
import numpy as np


class PhaseLockedEMA:
    def __init__(self, n_nodes, T=1440, alpha=0.15):
        self.N = n_nodes
        self.T = T
        self.alpha = alpha
        self.lambda_hat = np.zeros((n_nodes, T), dtype=np.float32)

    def update(self, t_mod, delta_D):
        """delta_D: (N,) observed non-negative dust increment this step."""
        delta_D = np.maximum(0.0, delta_D)
        self.lambda_hat[:, t_mod] = (
            (1 - self.alpha) * self.lambda_hat[:, t_mod] + self.alpha * delta_D
        )

    def predict(self, t_mod, horizon=1):
        """Predict cumulative dust over the next `horizon` steps from t_mod."""
        idx = [(t_mod + k) % self.T for k in range(horizon)]
        return self.lambda_hat[:, idx].sum(axis=1)

    def reset(self):
        self.lambda_hat.fill(0.0)
