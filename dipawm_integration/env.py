"""Gymnasium env over a CarDreamer vector env, following DiPA-WM's conventions (no carla/gym imports).

Needs one Python 3.10 env with CarDreamer (carla 0.9.15, gym 0.12.5), DiPA-WM and gymnasium;
``gym`` and ``gymnasium`` are separate packages and coexist. Build the CarDreamer env with
``task.make_task_env`` and wrap it:

    env = CarDreamerEnv(make_task_env("dipawm_right_turn_simple", []))
    obs, info = env.reset(seed=0)

Actions are normalized to [-1, 1]^2 and rescaled to CarDreamer's (acceleration, steer) range.
Collision, leaving the lane and reaching the destination are ``terminated``; the time limit is
``truncated`` (so DiPA-WM keeps ``cont = 1`` for it).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .features import VECTOR_KEY

# CarDreamer reports terminal conditions in `info` as 1-element bool arrays.
TERMINATING = ("is_collision", "out_of_lane", "destination_reached")
TIME_LIMIT = "time_exceeded"
INFO_SCALARS = (
    "episode_timesteps",
    "speed_norm",
    "wpt_dis",
    "num_completed",
    "r_waypoints",
    "r_speed",
    "r_collision",
    "r_out_of_lane",
)


class CarDreamerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cardreamer_env, render_mode: str | None = None) -> None:
        if render_mode is not None:
            raise ValueError("CarDreamerEnv has no render modes; use the birdeye tooling of CarDreamer.")
        self._env = cardreamer_env
        self._low = cardreamer_env.action_space.low.astype(np.float64)
        self._high = cardreamer_env.action_space.high.astype(np.float64)
        obs_shape = cardreamer_env.observation_space[VECTOR_KEY].shape
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=obs_shape, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=self._low.shape, dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        # Seeds the car-flow spacing (np.random). CARLA physics and the traffic manager
        # (config world.traffic.tm_seed) are not reseeded here.
        if seed is not None:
            np.random.seed(seed)
        obs = self._env.reset()
        return np.array(obs[VECTOR_KEY], dtype=np.float32), {}

    def step(self, action: np.ndarray):
        obs, reward, is_terminal, info = self._env.step(self._to_native_action(action))
        flags = {key: bool(np.asarray(info[key]).item()) for key in (*TERMINATING, TIME_LIMIT)}
        terminated = any(flags[key] for key in TERMINATING)
        truncated = flags[TIME_LIMIT] and not terminated
        if is_terminal != (terminated or truncated):
            raise RuntimeError(f"CarDreamer is_terminal={is_terminal} disagrees with terminal flags {flags}.")
        scalars = {key: float(info[key]) for key in INFO_SCALARS if key in info}
        return (
            np.array(obs[VECTOR_KEY], dtype=np.float32),
            float(reward),
            terminated,
            truncated,
            {**flags, **scalars},
        )

    def close(self) -> None:
        self._env.close()

    def action_from_control(self, control) -> np.ndarray:
        """The normalized action that makes ``step`` apply ``control`` (a ``carla.VehicleControl``)."""
        return self._to_normalized_action(self._env.unwrapped.get_action_from_control(control))

    def _to_native_action(self, action: np.ndarray) -> np.ndarray:
        """Map a normalized action in [-1, 1]^n onto CarDreamer's native action box."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self._low.shape:
            raise ValueError(f"Expected action of shape {self._low.shape}, got {action.shape}.")
        if np.any(np.abs(action) > 1.0 + 1e-6):
            raise ValueError(f"Normalized action must lie in [-1, 1], got {action}.")
        native = self._low + (np.clip(action, -1.0, 1.0) + 1.0) * 0.5 * (self._high - self._low)
        return native.astype(np.float32)

    def _to_normalized_action(self, native: np.ndarray) -> np.ndarray:
        """Inverse of ``_to_native_action``."""
        normalized = 2.0 * (np.asarray(native, dtype=np.float64) - self._low) / (self._high - self._low) - 1.0
        return normalized.astype(np.float32)
