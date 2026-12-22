import gymnasium as gym
import numpy as np

from . import ENV_ID


class PotentialRewardShaping(gym.Wrapper):

    def __init__(self, env, gamma=0.99):
        super().__init__(env)
        self.gamma = gamma
        self.previous_potential = 0.0

    def potential(self, observation):

        base_env = self.unwrapped

        inventory_position = (
            observation[:3]
            + observation[3:6]
            + observation[6:9]
        )

        shortage = np.maximum(
            base_env.reorder_point - inventory_position,
            0
        )

        return -float(np.sum(shortage))

    def reset(self, **kwargs):

        observation, info = self.env.reset(**kwargs)

        self.previous_potential = self.potential(observation)

        return observation, info

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        next_potential = self.potential(observation)

        shaping_reward = (
            self.gamma * next_potential
            - self.previous_potential
        )

        self.previous_potential = next_potential

        info = dict(info)
        info["base_reward"] = float(reward)
        info["shaping_reward"] = float(shaping_reward)

        shaped_reward = float(reward + shaping_reward)

        return (
            observation,
            shaped_reward,
            terminated,
            truncated,
            info
        )


def make_env(reward_shaping=False, gamma=0.99):

    env = gym.make(ENV_ID)

    if reward_shaping:
        env = PotentialRewardShaping(env, gamma=gamma)

    return env