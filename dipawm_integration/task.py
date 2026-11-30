"""CarDreamer task for the DiPA-WM integration (needs carla and car_dreamer).

``CarlaWptVectorEnv`` is a ``CarlaWptFixedEnv`` whose observation is a flat ego-frame vector
instead of images. Rewards, terminal conditions, the planner and the car flow are inherited
unchanged. The env is registered with gym from here and the task config is derived from an
existing ``tasks.yaml`` entry.
"""

from __future__ import annotations

import gym
import numpy as np
from car_dreamer import load_task_configs
from car_dreamer.carla_wpt_fixed_env import CarlaWptFixedEnv
from car_dreamer.toolkit import Flags
from car_dreamer.toolkit.planner.agents.navigation.basic_agent import BasicAgent
from car_dreamer.toolkit.planner.agents.navigation.local_planner import RoadOption
from gym import spaces
from gym.envs.registration import register

from .features import VECTOR_DIM, VECTOR_KEY, ego_frame_features

ENV_ID = "CarlaWptVectorEnv-v0"

# Task name -> the existing CarDreamer task whose route / flow / reward config it reuses.
BASE_TASKS = {
    "dipawm_right_turn_simple": "carla_right_turn_simple",
    "dipawm_right_turn_medium": "carla_right_turn_medium",
    "dipawm_right_turn_hard": "carla_right_turn_hard",
}


class CarlaWptVectorEnv(CarlaWptFixedEnv):
    """Fixed-route waypoint following with a flat vector observation (see ``features.py``)."""

    def __init__(self, config):
        super().__init__(config)
        # The observation space is computed in the base constructor, before a vector handler
        # can be registered, so it is rebuilt here.
        self._observer.register_simple_handler(
            VECTOR_KEY,
            self._vector_observation,
            spaces.Box(low=-np.inf, high=np.inf, shape=(VECTOR_DIM,), dtype=np.float32),
        )
        self.observation_space = self._get_observation_space()

    def make_expert(self) -> BasicAgent:
        """CARLA's ``BasicAgent`` driving the current episode's route. Call after every ``reset``
        (the ego vehicle and route are new). It only computes controls; ``step`` applies them.

        Traffic lights are ignored because the observation does not show them.
        """
        agent = BasicAgent(
            self.get_ego_vehicle(),
            target_speed=self._config.reward.desired_speed * 3.6,  # m/s -> km/h
            opt_dict={"dt": self._config.world.fixed_delta_seconds, "ignore_traffic_lights": True},
        )
        route = self.ego_planner.get_carla_route()
        agent.set_global_plan([(waypoint, RoadOption.LANEFOLLOW) for waypoint in route])
        return agent

    def _vector_observation(self, env_state) -> np.ndarray:
        ego = self.get_ego_vehicle()
        transform = ego.get_transform()
        velocity = ego.get_velocity()
        return ego_frame_features(
            ego_xy=(transform.location.x, transform.location.y),
            ego_yaw_deg=transform.rotation.yaw,
            ego_velocity_xy=(velocity.x, velocity.y),
            ego_yaw_rate_deg=ego.get_angular_velocity().z,
            waypoints=env_state["ego_waypoints"],
        )


register(id=ENV_ID, entry_point="dipawm_integration.task:CarlaWptVectorEnv")


def load_vector_task_config(task_name: str, argv: list[str] | None = None):
    """Config for a ``BASE_TASKS`` entry: the base task's route/reward/terminal settings with
    vector observation, continuous actions and no OpenCV display."""
    if task_name not in BASE_TASKS:
        raise KeyError(f"Unknown task {task_name!r}; available: {sorted(BASE_TASKS)}")
    config = load_task_configs(BASE_TASKS[task_name]).update(
        {
            "env.name": ENV_ID,
            # `collision` is required: CarlaBaseEnv.is_collision() reads obs["collision"].
            "env.observation.enabled": ["collision"],
            "env.action.discrete": False,
            "env.display.enable": False,
            "env.eval": False,
        }
    )
    return Flags(config).parse(argv or [])  # unknown --flags raise


def make_task_env(task_name: str, argv: list[str] | None = None):
    """The CarDreamer (gym 0.12.5) env for a ``BASE_TASKS`` entry; needs a running CARLA server."""
    config = load_vector_task_config(task_name, argv)
    return gym.make(ENV_ID, config=config.env)
