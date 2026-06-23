"""
Algorithm 3: Maskable PPO with observation/reward normalization.
"""
import importlib.util
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def mask_fn(env) -> np.ndarray:
    return env.action_masks()


def linear_schedule(initial_value: float, final_value: float = 0.0):
    """Manual linear schedule — works on all SB3 versions."""
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def make_ppo(env, tensorboard_log="./tb_logs/", seed=0):
    if importlib.util.find_spec("tensorboard") is None:
        tensorboard_log = None

    env = ActionMasker(env, mask_fn)
    vec_env = DummyVecEnv([lambda: env])
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    model = MaskablePPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=linear_schedule(2.5e-4, 1e-5),  # OK as schedule
        n_steps=1440,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,                                 # FIXED: plain float, not schedule
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
        tensorboard_log=tensorboard_log,
        seed=seed,
    )
    return model, vec_env
