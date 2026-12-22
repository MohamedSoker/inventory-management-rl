
import numpy as np
from inventory_rl.environment import InventoryEnv
from inventory_rl.wrappers import make_env

def test_reset_initial_state():
    env = InventoryEnv()
    try:
        obs, info = env.reset(seed=42)

        assert obs.shape == (10,)
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(obs[:3], [10, 10, 10])
        assert obs[9] == 30
        assert isinstance(info, dict)
    finally:
        env.close()


def test_step_returns_valid_transition():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        action = np.array([1, 0, 0], dtype=np.int8)

        result = env.step(action)

        assert isinstance(result, tuple)
        assert len(result) == 5

        obs, reward, terminated, truncated, info = result

        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert not (terminated and truncated)
        assert isinstance(info, dict)
    finally:
        env.close()


def test_episode_truncates_at_max_days():
    env = make_env()

    try:
        obs, info = env.reset(seed=42)

        base_env = env.unwrapped
        base_env.demand_rates = np.zeros(3, dtype=int)

        action = np.zeros(3, dtype=np.int8)

        for day in range(base_env.max_days):
            obs, reward, terminated, truncated, info = env.step(action)

            assert terminated is False

            if day < base_env.max_days - 1:
                assert truncated is False
            else:
                assert truncated is True

        assert base_env.current_day == base_env.max_days
        assert obs[-1] == 0

    finally:
        env.close()


def test_lead_time_delivery():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        env.demand_rates = np.zeros(3, dtype=int)

        order_action = np.array([1, 0, 0], dtype=np.int8)
        no_order = np.zeros(3, dtype=np.int8)

        # Day 1: place order
        obs, _, _, _, _ = env.step(order_action)

        assert obs[6] == 5
        assert obs[3] == 0
        np.testing.assert_array_equal(env.inventory, [10, 10, 10])

        # Day 2: order is due tomorrow
        obs, _, _, _, _ = env.step(no_order)

        assert obs[3] == 5
        assert obs[6] == 0
        np.testing.assert_array_equal(env.inventory, [10, 10, 10])

        # Day 3: delivery arrives
        obs, _, _, _, _ = env.step(no_order)

        np.testing.assert_array_equal(env.inventory, [15, 10, 10])
        assert obs[3] == 0
    finally:
        env.close()


def test_order_quantity_respects_supplier_capacity():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        env.demand_rates = np.zeros(3, dtype=int)

        action = np.ones(3, dtype=np.int8)

        obs, _, _, _, _ = env.step(action)

        expected_orders = np.array([5, 10, 5])

        np.testing.assert_array_equal(
            obs[6:9],
            expected_orders
        )

        np.testing.assert_array_equal(
            env.get_inventory_position(),
            [15, 20, 15]
        )
    finally:
        env.close()


def test_reward_matches_accounting_components():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        env.demand_rates = np.zeros(3, dtype=int)

        action = np.ones(3, dtype=np.int8)

        obs, reward, terminated, truncated, info = env.step(action)

        expected_reward = (
            info["revenue"]
            - info["purchase_cost"]
            - info["holding_cost"]
            - info["stockout_cost"]
        )

        assert np.isclose(reward, expected_reward)

        assert np.isclose(
            np.sum(info["product_rewards"]),
            reward
        )
    finally:
        env.close()


def test_no_order_if_delivery_cannot_arrive_before_horizon():
    env = InventoryEnv()
    try:
        env.reset(seed=42)
        env.demand_rates = np.zeros(3, dtype=int)

        no_order = np.zeros(3, dtype=np.int8)

        # Advance to day 28
        for _ in range(env.max_days - env.lead_time):
            env.step(no_order)

        assert env.current_day == 28

        # Attempt to order on day 29
        action = np.ones(3, dtype=np.int8)
        obs, _, terminated, truncated, info = env.step(action)

        assert env.current_day == 29
        assert len(env.pending_orders) == 0
        np.testing.assert_array_equal(obs[3:9], np.zeros(6))

        assert terminated is False
        assert truncated is False
    finally:
        env.close()
