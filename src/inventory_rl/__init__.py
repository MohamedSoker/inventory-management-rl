from gymnasium.envs.registration import register, registry

ENV_ID = "InventoryManagement-v0"

if ENV_ID not in registry:
    register(
        id=ENV_ID,
        entry_point="inventory_rl.environment:InventoryEnv",
        max_episode_steps=30,
    )

from .environment import InventoryEnv

__all__ = ["InventoryEnv", "ENV_ID"]