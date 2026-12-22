import numpy as np


def fixed_policy_agent(env):
    inventory_position = env.get_inventory_position()

    action = np.where(
        inventory_position < env.reorder_point,
        1,
        0
    ).astype(np.int8)

    return action


def random_policy_agent(env):
    return env.action_space.sample()