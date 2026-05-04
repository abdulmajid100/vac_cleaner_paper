"""
Evaluation: compares PPO, Random, Greedy on paper metrics.
"""
import os
import argparse
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env.textile_env import TextileEnv
from agents.baselines import RandomAgent, GreedyAgent
from agents.ppo_agent import mask_fn


def run_episode(env, policy_fn):
    obs, _ = env.reset()
    risks, peaks = [], []
    intercepted = 0.0
    generated = 0.0
    E_threshold = 5.0
    prev_E = env.E.copy()
    done = False
    while not done:
        action = policy_fn(obs)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        risks.append(info["mean_risk"])
        peaks.append(info["peak_exposure"])
        cleared_mask = (env.E == 0) & (prev_E > 0)
        safe_mask = prev_E < E_threshold
        intercepted += float(prev_E[cleared_mask & safe_mask].sum())
        generated += float(env.D.sum() + env.E.sum())
        prev_E = env.E.copy()
    return {
        "mean_risk": float(np.mean(risks)),
        "peak_exposure": float(np.max(peaks)),
        "interception_eff": intercepted / (generated + 1e-8),
    }


def eval_baselines(agent_name, n_episodes=5, topology_seed=42):
    results = []
    for s in range(n_episodes):
        env = TextileEnv(
            T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
            seed=topology_seed,
            topology_kwargs={"n_rows": 4, "n_cols": 5, "n_hotspots": 3},
        )
        env.reset(seed=s)
        if agent_name == "random":
            ag = RandomAgent(env); pf = lambda o: ag.act(o)
        else:
            ag = GreedyAgent(env); pf = lambda o: ag.act(o)
        results.append(run_episode(env, pf))
    return _summarize(results)


def eval_ppo(model_stem, n_episodes=5, topology_seed=42):
    # Load VecNormalize stats
    vecnorm_path = f"{model_stem}_vecnorm.pkl"
    results = []
    for s in range(n_episodes):
        raw_env = TextileEnv(
            T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
            seed=topology_seed,
            topology_kwargs={"n_rows": 4, "n_cols": 5, "n_hotspots": 3},
        )
        raw_env.reset(seed=s)
        wrapped = ActionMasker(raw_env, mask_fn)
        vec = DummyVecEnv([lambda: wrapped])
        if os.path.exists(vecnorm_path):
            vec = VecNormalize.load(vecnorm_path, vec)
            vec.training = False
            vec.norm_reward = False

        model = MaskablePPO.load(model_stem)
        obs = vec.reset()
        risks, peaks = [], []
        intercepted = 0.0
        generated = 0.0
        E_threshold = 5.0
        prev_E = raw_env.E.copy()
        done = False
        while not done:
            action_masks = raw_env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
            obs, reward, dones, infos = vec.step(action)
            info = infos[0]
            done = dones[0]
            risks.append(info["mean_risk"])
            peaks.append(info["peak_exposure"])
            cleared = (raw_env.E == 0) & (prev_E > 0)
            safe = prev_E < E_threshold
            intercepted += float(prev_E[cleared & safe].sum())
            generated += float(raw_env.D.sum() + raw_env.E.sum())
            prev_E = raw_env.E.copy()
        results.append({
            "mean_risk": float(np.mean(risks)),
            "peak_exposure": float(np.max(peaks)),
            "interception_eff": intercepted / (generated + 1e-8),
        })
    return _summarize(results)


def _summarize(results):
    keys = results[0].keys()
    return {k: (np.mean([r[k] for r in results]),
                np.std([r[k] for r in results])) for k in keys}


def print_summary(name, summary):
    print(f"\n=== {name} ===")
    for k, (m, s) in summary.items():
        print(f"  {k:20s}: {m:+.4f} ± {s:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ppo_textile")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    stem = args.model[:-4] if args.model.endswith(".zip") else args.model

    print_summary("Random", eval_baselines("random", n_episodes=args.episodes))
    print_summary("Greedy", eval_baselines("greedy", n_episodes=args.episodes))

    if os.path.exists(f"{stem}.zip"):
        print_summary(f"PPO ({stem}.zip)", eval_ppo(stem, n_episodes=args.episodes))
    else:
        print(f"\n(!) '{stem}.zip' not found — train first:")
        print(f"    python train.py --timesteps 500000 --save {stem}")


if __name__ == "__main__":
    main()
