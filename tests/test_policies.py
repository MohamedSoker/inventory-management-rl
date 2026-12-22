import numpy as np

from inventory_rl.environment import InventoryEnv
from inventory_rl.policies import fixed_policy_agent, random_policy_agent


def test_fixed_policy():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        env.inventory = np.array([14, 20, 9])

        action = fixed_policy_agent(env)

        np.testing.assert_array_equal(action, [1, 0, 1])
        assert env.action_space.contains(action)
    finally:
        env.close()


def test_random_policy():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        env.action_space.seed(123)

        action = random_policy_agent(env)

        assert env.action_space.contains(action)
    finally:
        env.close()
