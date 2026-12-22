
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class InventoryEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.num_products = 3
        self.max_days = 30
        self.lead_time = 2

        self.demand_rates = np.array([5, 8, 3])

        self.action_space = spaces.MultiBinary(self.num_products)

        self.purchase_costs = np.array([10, 8, 18])
        self.holding_cost = 1
        self.stockout_penalty = 5

        self.prices = np.array([20, 15, 30])
        self.reorder_point = np.array([15, 20, 10])
        self.target_inventory = np.array([20, 30, 25])
        self.max_order_quantity = np.array([5, 10, 5])

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(10,),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_day = 0
        self.inventory = np.array([10, 10, 10])
        self.pending_orders = []

        observation = self.get_observation()
        info = {}

        return observation, info

    def get_observation(self):
        pending_tomorrow = np.zeros(self.num_products)
        pending_after_tomorrow = np.zeros(self.num_products)

        for order in self.pending_orders:
            product_id = order["product_id"]
            quantity = order["quantity"]

            remaining_days = order["arrival_day"] - self.current_day

            if remaining_days == 1:
                pending_tomorrow[product_id] += quantity
            elif remaining_days == 2:
                pending_after_tomorrow[product_id] += quantity

        remaining_days = self.max_days - self.current_day

        observation = np.concatenate([
            self.inventory,
            pending_tomorrow,
            pending_after_tomorrow,
            [remaining_days]
        ])

        return observation.astype(np.float32)

    def step(self, binary_action):

        # 1. Move to next day
        self.current_day += 1

        # 2. Receive pending deliveries
        remaining_orders = []

        for order in self.pending_orders:
            product_id = order["product_id"]
            quantity = order["quantity"]

            remaining_days = order["arrival_day"] - self.current_day

            if remaining_days <= 0:
                self.inventory[product_id] += quantity
            else:
                remaining_orders.append(order)

        self.pending_orders = remaining_orders

        # 3. Place new orders
        inventory_position = self.get_inventory_position()

        can_receive_order = (
            self.current_day + self.lead_time <= self.max_days
        )

        order_quantity = np.where(
            (binary_action == 1) & can_receive_order,
            np.minimum(
                np.maximum(
                    self.target_inventory - inventory_position, 0
                ),
                self.max_order_quantity
            ),
            0
        )

        for i, quantity in enumerate(order_quantity):
            if quantity > 0:
                self.pending_orders.append({
                    "product_id": i,
                    "quantity": int(quantity),
                    "arrival_day": self.current_day + self.lead_time
                })

        # 4. Generate customer demand
        demand = self.np_random.poisson(self.demand_rates)

        # 5. Calculate sales
        sales = np.minimum(self.inventory, demand)
        unmet_demand = np.maximum(demand - self.inventory, 0)

        # 6. Update inventory
        self.inventory = self.inventory - sales

        # 7. Calculate reward
        revenue = np.sum(sales * self.prices)

        purchase_total_cost = np.sum(
            self.purchase_costs * order_quantity
        )

        total_holding_cost = np.sum(
            self.inventory * self.holding_cost
        )

        total_stockout_penalty = np.sum(
            unmet_demand * self.stockout_penalty
        )

        reward = (
            revenue
            - purchase_total_cost
            - total_holding_cost
            - total_stockout_penalty
        )

        # 8. Build new observation
        observation = self.get_observation()

        # 9. Check episode ending
        terminated = False
        truncated = False

        product_rewards = (
            sales * self.prices
            - order_quantity * self.purchase_costs
            - self.inventory * self.holding_cost
            - unmet_demand * self.stockout_penalty
        )

        info = {
            "product_rewards": product_rewards,
            "demand": demand,
            "sales": sales,
            "unmet_demand": unmet_demand,
            "revenue": revenue,
            "purchase_cost": purchase_total_cost,
            "holding_cost": total_holding_cost,
            "stockout_cost": total_stockout_penalty
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    def get_inventory_position(self):
        inventory_position = np.copy(self.inventory)

        for order in self.pending_orders:
            product_id = order["product_id"]
            quantity = order["quantity"]

            inventory_position[product_id] += quantity

        return inventory_position

