"""Ego-frame vector features for the DiPA-WM integration. Pure numpy: no carla / gym imports,
so this module is testable without CARLA.

Frame convention: x forward, y LEFT. CARLA's +y is to the right and CarDreamer negates the
steer command before handing it to CARLA, so a positive action steer is a left turn. Using
left-positive here keeps observations and actions consistent.
"""

from __future__ import annotations

import numpy as np

VECTOR_KEY = "vector"  # key of the vector in the CarDreamer observation dict
NUM_LOOKAHEAD = 5
EGO_DIMS = 3  # forward speed, leftward speed, yaw rate
WAYPOINT_DIMS = 4  # forward, left, sin(relative yaw), cos(relative yaw)
VECTOR_DIM = EGO_DIMS + NUM_LOOKAHEAD * WAYPOINT_DIMS


def ego_frame_features(
    ego_xy: tuple[float, float],
    ego_yaw_deg: float,
    ego_velocity_xy: tuple[float, float],
    ego_yaw_rate_deg: float,
    waypoints: list[tuple[float, float, float]],
) -> np.ndarray:
    """Build the observation vector.

    ``waypoints`` are the planner's ``(x, y, yaw_deg)`` tuples, nearest first. The first
    ``NUM_LOOKAHEAD`` are used; if fewer remain, the last one is repeated so the vector
    keeps a fixed size. An empty list is an error: the planner always keeps the route
    non-empty until the destination terminal fires.
    """
    if len(waypoints) == 0:
        raise ValueError("ego_frame_features needs at least one waypoint.")

    yaw = np.deg2rad(ego_yaw_deg)
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)

    def to_ego(dx: float, dy: float) -> tuple[float, float]:
        # World (CARLA) offset -> (forward, left). CARLA yaw rotates x toward +y (right).
        forward = dx * cos_yaw + dy * sin_yaw
        left = dx * sin_yaw - dy * cos_yaw
        return forward, left

    vel_forward, vel_left = to_ego(*ego_velocity_xy)
    features = [vel_forward, vel_left, np.deg2rad(-ego_yaw_rate_deg)]  # left-positive yaw rate

    for i in range(NUM_LOOKAHEAD):
        wx, wy, wyaw_deg = waypoints[min(i, len(waypoints) - 1)]
        forward, left = to_ego(wx - ego_xy[0], wy - ego_xy[1])
        rel_yaw = np.deg2rad(wyaw_deg) - yaw
        # sin sign flipped to match the left-positive convention.
        features.extend([forward, left, -np.sin(rel_yaw), np.cos(rel_yaw)])

    return np.asarray(features, dtype=np.float32)
