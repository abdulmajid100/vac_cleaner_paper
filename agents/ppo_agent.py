"""
Algorithm 3: Maskable PPO with observation/reward normalization.
"""
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def mask_fn(env):
    return env.action_masks()


def make_ppo(env, tensorboard_log="./tb_logs/", seed=0):
    # 1) Wrap with action masking
    env = ActionMasker(env, mask_fn)
    # 2) Vectorize (single env)
    vec_env = DummyVecEnv([lambda: env])
    # 3) Normalize observations + rewards (HUGE impact on learning)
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
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log=tensorboard_log,
        seed=seed,
    )
    # Return the model AND the vec_env so we can save normalization stats
    return model, vec_env
