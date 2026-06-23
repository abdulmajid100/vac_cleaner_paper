"""
Main training entry point.
"""
import argparse
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib.common.wrappers import ActionMasker
from env.textile_env import TextileEnv
from agents.ppo_agent import make_ppo, mask_fn
from env.uniform_topology_gen import generate_uniform_topology


# ──────────────────────────────────────────────────────────────────────────
# Custom callback: saves VecNormalize stats whenever a new best model is found
# ──────────────────────────────────────────────────────────────────────────
class SaveVecNormalizeCallback(BaseCallback):
    """Saves VecNormalize stats to disk whenever EvalCallback saves a new best model."""

    def __init__(self, vec_env, save_path, verbose=0):
        super().__init__(verbose)
        self.vec_env = vec_env
        self.save_path = save_path

    def _on_step(self) -> bool:
        # Triggered by EvalCallback only when a new best is found
        self.vec_env.save(self.save_path)
        if self.verbose > 0:
            print(f"  → Saved VecNormalize to {self.save_path}")
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=str, default="ppo_textile")
    parser.add_argument("--peak-reward-weight", type=float, default=0.0)
    parser.add_argument("--topology", type=str, default="uniform",
                        choices=["uniform", "stochastic"])
    parser.add_argument("--row-nodes-between", type=int, default=3)
    parser.add_argument("--col-nodes-between", type=int, default=2)
    parser.add_argument("--eval-freq", type=int, default=20_000)
    args = parser.parse_args()

    save_name = args.save[:-4] if args.save.endswith(".zip") else args.save
    best_dir = f"./best_{save_name}"

    topology_kwargs = {"n_rows": 4, "n_cols": 5, "n_hotspots": 3}
    topology_fn = None
    if args.topology == "uniform":
        topology_fn = generate_uniform_topology
        topology_kwargs.update({
            "row_nodes_between": args.row_nodes_between,
            "col_nodes_between": args.col_nodes_between,
        })

    def make_env():
        return TextileEnv(
            T=1440, max_steps=1440, beta=0.05, alpha_ema=0.15,
            peak_weight=args.peak_reward_weight,
            seed=args.seed,
            topology_kwargs=topology_kwargs,
            topology_fn=topology_fn,
        )

    env = make_env()
    print(f"Env ready. topology={args.topology} N={env.N} nodes, "
          f"action_dim={env.action_space.n}")

    # Build training env (wrapped inside make_ppo)
    model, vec_env = make_ppo(env, seed=args.seed)

    # Build eval env with the SAME wrappers (ActionMasker → DummyVecEnv → VecNormalize)
    raw_eval = make_env()
    eval_wrapped = ActionMasker(raw_eval, mask_fn)
    eval_vec = DummyVecEnv([lambda: eval_wrapped])
    eval_vec = VecNormalize(
        eval_vec,
        norm_obs=True,
        norm_reward=False,    # raw reward at eval
        clip_obs=10.0,
        gamma=0.99,
        training=False,       # frozen normalization stats
    )
    # Share stats with training env (will sync automatically each eval)
    eval_vec.obs_rms = vec_env.obs_rms
    eval_vec.ret_rms = vec_env.ret_rms

    # ─── CALLBACKS ──────────────────────────────────────────────────────
    # Inner callback: saves VecNormalize next to best_model.zip on every new best
    save_vec_callback = SaveVecNormalizeCallback(
        vec_env=vec_env,
        save_path=f"{best_dir}/vecnormalize.pkl",
        verbose=1,
    )

    # Outer callback: standard EvalCallback that triggers the inner one on new best
    eval_callback = EvalCallback(
        eval_vec,
        best_model_save_path=best_dir,
        log_path="./eval_logs/",
        eval_freq=args.eval_freq,
        n_eval_episodes=3,
        deterministic=True,
        render=False,
        callback_on_new_best=save_vec_callback,   # ← KEY LINE
        verbose=1,
    )

    # ─── TRAIN ──────────────────────────────────────────────────────────
    model.learn(
        total_timesteps=args.timesteps,
        progress_bar=True,
        callback=eval_callback,
    )

    # Save final model + final norm stats (in addition to best_dir/)
    model.save(save_name)
    vec_env.save(f"{save_name}_vecnorm.pkl")
    print(f"\nFinal model:  {save_name}.zip")
    print(f"Final norm:   {save_name}_vecnorm.pkl")
    print(f"Best model:   {best_dir}/best_model.zip")
    print(f"Best norm:    {best_dir}/vecnormalize.pkl")


if __name__ == "__main__":
    main()
