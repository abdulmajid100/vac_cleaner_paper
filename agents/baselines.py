"""
Non-learning baselines for comparison against PPO.
Both follow the same gym interface: act(obs, env) -> action_int.
"""
import numpy as np


class RandomAgent:
    def __init__(self, env):
        self.env = env

    def act(self, obs=None):
        return self.env.action_space.sample()


class GreedyAgent:
    """
    Moves one step toward the neighbor whose D_i (instantaneous dust) is highest.
    Ties broken by lambda_hat at current t_mod. Stays if current node has max D.
    """
    def __init__(self, env):
        self.env = env

    def act(self, obs=None):
        env = self.env
        cur = env.agent
        nbrs = env.neighbors[cur]
        if not nbrs:
            return 0
        # Score each neighbor: current D + lookahead via lambda_hat
        t_mod = env.t % env.T
        scores = []
        for nb in nbrs:
            scores.append(env.D[nb] + env.lambda_hat[nb, t_mod])
        cur_score = env.D[cur]  # staying cleans current node
        if cur_score >= max(scores):
            return 0  # stay & clean
        best = int(np.argmax(scores))
        return best + 1  # actions 1..k map to neighbors
