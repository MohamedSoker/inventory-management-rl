import numpy as np
import gymnasium as gym

from inventory_rl.wrappers import make_env


def test_environment_registration_and_time_limit():

    env = make_env()

    try:
        assert isinstance(env, gym.wrappers.TimeLimit)
        assert env.spec.max_episode_steps == 30

        obs, info = env.reset(seed=42)

        action = np.zeros(3, dtype=np.int8)

        for _ in range(30):
            obs, reward, terminated, truncated, info = env.step(action)

        assert terminated is False
        assert truncated is True

    finally:
        env.close()


def test_reward_shaping_decomposition():

    env = make_env(reward_shaping=True)

    try:
        env.reset(seed=42)

        env.unwrapped.demand_rates = np.zeros(3, dtype=int)

        action = np.array([1, 0, 0], dtype=np.int8)

        obs, reward, terminated, truncated, info = env.step(action)

        expected_reward = (
            info["base_reward"]
            + info["shaping_reward"]
        )

        assert np.isclose(reward, expected_reward)

    finally:
        env.close()