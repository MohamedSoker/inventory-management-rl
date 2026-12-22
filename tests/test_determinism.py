import numpy as np
from inventory_rl.environment import InventoryEnv


def run_trajectory(seed):
    env = InventoryEnv()

    obs, info = env.reset(seed=seed)

    actions = [
        np.array([1, 0, 0], dtype=np.int8),
        np.array([0, 1, 0], dtype=np.int8),
        np.array([0, 0, 1], dtype=np.int8)
    ]

    trajectory = []

    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)

        trajectory.append(
            (obs.copy(), reward, terminated, truncated)
        )

    env.close()

    return trajectory


def test_same_seed_produces_same_trajectory():
    trajectory_1 = run_trajectory(seed=123)
    trajectory_2 = run_trajectory(seed=123)

    for result_1, result_2 in zip(trajectory_1, trajectory_2):
        obs_1, reward_1, terminated_1, truncated_1 = result_1
        obs_2, reward_2, terminated_2, truncated_2 = result_2

        np.testing.assert_array_equal(obs_1, obs_2)

        assert reward_1 == reward_2
        assert terminated_1 == terminated_2
        assert truncated_1 == truncated_2
