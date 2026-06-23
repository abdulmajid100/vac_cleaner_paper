"""
Evaluation: compares PPO, Random, Greedy on paper metrics.
Loads VecNormalize stats so PPO sees the same observation distribution as during training.
"""
import os
import argparse
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env.textile_env import TextileEnv
from env.uniform_topology_gen import generate_uniform_topology
from agents.baselines import RandomAgent, GreedyAgent
from agents.ppo_agent import mask_fn


def make_env(topology="uniform", seed=42, episode_seed=None):
    topology_kwargs = {"n_rows": 4, "n_cols": 5, "n_hotspots": 3}
    topology_fn = None
    if topology == "uniform":
        topology_fn = generate_uniform_topology
        topology_kwargs.update({"row_nodes_between": 3, "col_nodes_between": 2})
    env = TextileEnv(
        T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
        seed=seed,
        topology_kwargs=topology_kwargs,
        topology_fn=topology_fn,
    )
    if episode_seed is not None:
        env.reset(seed=episode_seed)
    return env


def run_episode_raw(env, policy_fn):
    """Run a baseline (no normalization needed)."""
    obs, _ = env.reset()
    risks, peaks = [], []
    intercepted, generated = 0.0, 0.0
    E_threshold = 5.0
    prev_E = env.E.copy()
    done = False
    while not done:
        action = policy_fn(obs)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        risks.append(info["mean_risk"])
        peaks.append(info["peak_exposure"])
        cleared = (env.E == 0) & (prev_E > 0)
        safe = prev_E < E_threshold
        intercepted += float(prev_E[cleared & safe].sum())
        generated += float(env.D.sum() + env.E.sum())
        prev_E = env.E.copy()
    return {
        "mean_risk": float(np.mean(risks)),
        "peak_exposure": float(np.max(peaks)),
        "interception_eff": intercepted / (generated + 1e-8),
    }


def run_episode_ppo(model, vec_env, raw_env):
    """Run PPO through VecNormalize wrapper."""
    obs = vec_env.reset()
    risks, peaks = [], []
    intercepted, generated = 0.0, 0.0
    E_threshold = 5.0
    prev_E = raw_env.E.copy()
    done = False
    while not done:
        action_masks = raw_env.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
        obs, reward, dones, infos = vec_env.step(action)
        info = infos[0]
        done = bool(dones[0])
        risks.append(info["mean_risk"])
        peaks.append(info["peak_exposure"])
        cleared = (raw_env.E == 0) & (prev_E > 0)
        safe = prev_E < E_threshold
        intercepted += float(prev_E[cleared & safe].sum())
        generated += float(raw_env.D.sum() + raw_env.E.sum())
        prev_E = raw_env.E.copy()
    return {
        "mean_risk": float(np.mean(risks)),
        "peak_exposure": float(np.max(peaks)),
        "interception_eff": intercepted / (generated + 1e-8),
    }


def eval_baseline(agent_name, n_episodes=5):
    results = []
    for s in range(n_episodes):
        env = make_env(episode_seed=s)
        if agent_name == "random":
            ag = RandomAgent(env)
        else:
            ag = GreedyAgent(env)
        results.append(run_episode_raw(env, lambda o: ag.act(o)))
    return _summarize(results)


def eval_ppo(model_path, vecnorm_path, n_episodes=5):
    if not os.path.exists(model_path + ".zip"):
        print(f"(!) Model not found: {model_path}.zip")
        return None
    if not os.path.exists(vecnorm_path):
        print(f"(!) VecNormalize stats not found: {vecnorm_path}")
        print("    PPO will receive WRONG observations and perform poorly.")
        print("    Make sure training saved both files.")
        return None

    model = MaskablePPO.load(model_path)
    results = []
    for s in range(n_episodes):
        raw_env = make_env(episode_seed=s)
        wrapped = ActionMasker(raw_env, mask_fn)
        vec = DummyVecEnv([lambda: wrapped])
        vec = VecNormalize.load(vecnorm_path, vec)
        vec.training = False           # don't update running stats
        vec.norm_reward = False        # we want raw rewards for metrics
        results.append(run_episode_ppo(model, vec, raw_env))
    return _summarize(results)


def _summarize(results):
    keys = results[0].keys()
    return {k: (np.mean([r[k] for r in results]),
                np.std([r[k] for r in results])) for k in keys}


def print_summary(name, summary):
    if summary is None:
        print(f"\n=== {name} === SKIPPED")
        return
    print(f"\n=== {name} ===")
    for k, (m, s) in summary.items():
        print(f"  {k:20s}: {m:+.4f} ± {s:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ppo_textile",
                        help="Path stem (no .zip). e.g., 'ppo_textile' or "
                             "'./best_ppo_textile/best_model'")
    parser.add_argument("--vecnorm", type=str, default=None,
                        help="Path to *_vecnorm.pkl. Auto-detected if omitted.")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    stem = args.model[:-4] if args.model.endswith(".zip") else args.model

    # Auto-detect VecNormalize file
    if args.vecnorm:
        vecnorm_path = args.vecnorm
    else:
        # Try common locations
        candidates = [
            f"{stem}_vecnorm.pkl",                          # ppo_textile_vecnorm.pkl
            f"{os.path.dirname(stem)}/vecnormalize.pkl",    # in same dir as best_model
            "ppo_textile_vecnorm.pkl",                      # default training save
        ]
        vecnorm_path = next((p for p in candidates if os.path.exists(p)), candidates[0])

    print(f"Model:       {stem}.zip")
    print(f"VecNormalize: {vecnorm_path}")
    print()

    print_summary("Random", eval_baseline("random", n_episodes=args.episodes))
    print_summary("Greedy", eval_baseline("greedy", n_episodes=args.episodes))
    print_summary(f"PPO ({stem}.zip)",
                  eval_ppo(stem, vecnorm_path, n_episodes=args.episodes))


if __name__ == "__main__":
    main()
