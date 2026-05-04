from env.textile_env import TextileEnv
env = TextileEnv(seed=42, topology_kwargs={"n_rows": 3, "n_cols": 4})
obs, _ = env.reset()
print(f"N nodes: {env.N}, obs dim: {obs.shape}, action dim: {env.action_space.n}")
for _ in range(10):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    print(f"t={env.t} reward={r:.3f} mean_risk={info['mean_risk']:.4f}")
