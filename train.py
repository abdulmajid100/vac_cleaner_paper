"""
Main training entry point.
"""
import argparse
from env.textile_env import TextileEnv
from agents.ppo_agent import make_ppo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=str, default="ppo_textile")
    args = parser.parse_args()

    # Strip .zip if user included it
    save_name = args.save[:-4] if args.save.endswith(".zip") else args.save

    env = TextileEnv(
        T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
        seed=args.seed,
        topology_kwargs={"n_rows": 4, "n_cols": 5, "n_hotspots": 3},
    )
    print(f"Env ready. N={env.N} nodes, action_dim={env.action_space.n}")

    model, vec_env = make_ppo(env, seed=args.seed)
    model.learn(total_timesteps=args.timesteps, progress_bar=True)

    # Save both the model AND the normalization stats
    model.save(save_name)
    vec_env.save(f"{save_name}_vecnorm.pkl")
    print(f"Saved model to {save_name}.zip and norm stats to {save_name}_vecnorm.pkl")


if __name__ == "__main__":
    main()
