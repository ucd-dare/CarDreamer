"""CARLA-free tests: feature geometry and the gymnasium env against a stub CarDreamer env.

Run from the CarDreamer repo root in any env with numpy, gymnasium and pytest:
    python -m pytest dipawm_integration/tests
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dipawm_integration.env import CarDreamerEnv
from dipawm_integration.features import NUM_LOOKAHEAD, VECTOR_DIM, VECTOR_KEY, ego_frame_features


def test_waypoint_ahead_and_left_in_ego_frame() -> None:
    # Ego at origin facing CARLA +x (yaw 0). CARLA +y is RIGHT, so a waypoint at y=-2 is to the LEFT.
    vec = ego_frame_features((0.0, 0.0), 0.0, (3.0, 0.0), 0.0, [(10.0, -2.0, 0.0)])
    assert vec.shape == (VECTOR_DIM,)
    assert vec[0] == pytest.approx(3.0) and vec[1] == pytest.approx(0.0)
    assert vec[3] == pytest.approx(10.0)  # forward
    assert vec[4] == pytest.approx(2.0)  # left positive
    assert vec[5] == pytest.approx(0.0) and vec[6] == pytest.approx(1.0)  # same heading


def test_rotated_ego_and_relative_heading() -> None:
    # Ego yaw 90 deg faces CARLA +y. A waypoint at +y is straight ahead; heading 90+30 is rotated
    # clockwise (toward the right) relative to ego, so left-positive sin is negative.
    vec = ego_frame_features((1.0, 1.0), 90.0, (0.0, 2.0), 10.0, [(1.0, 6.0, 120.0)])
    assert vec[0] == pytest.approx(2.0)  # moving forward
    assert vec[2] == pytest.approx(-np.deg2rad(10.0))  # CARLA positive yaw rate = turning right
    assert vec[3] == pytest.approx(5.0) and vec[4] == pytest.approx(0.0, abs=1e-6)
    assert vec[5] == pytest.approx(-0.5, abs=1e-6) and vec[6] == pytest.approx(np.cos(np.deg2rad(30.0)))


def test_short_route_repeats_last_waypoint_and_empty_raises() -> None:
    vec = ego_frame_features((0.0, 0.0), 0.0, (0.0, 0.0), 0.0, [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    forwards = vec[3::4][:NUM_LOOKAHEAD]
    assert forwards.tolist() == [1.0, 2.0, 2.0, 2.0, 2.0]
    with pytest.raises(ValueError):
        ego_frame_features((0.0, 0.0), 0.0, (0.0, 0.0), 0.0, [])


class _StubCarDreamer:
    """Mimics the CarDreamer env surface the wrapper uses: 4-tuple step, Dict obs, bool-array flags."""

    action_space = SimpleNamespace(low=np.array([-3.0, -1.0], np.float32), high=np.array([3.0, 1.0], np.float32))
    observation_space = {VECTOR_KEY: SimpleNamespace(shape=(VECTOR_DIM,))}

    def __init__(self) -> None:
        self.t = 0
        self.closed = False
        self.actions: list[np.ndarray] = []
        self.terminal_at: dict[int, str] = {}
        self.report_terminal = True

    def reset(self):
        self.t = 0
        return {VECTOR_KEY: np.zeros(VECTOR_DIM, np.float32)}

    def step(self, action):
        self.actions.append(np.asarray(action))
        self.t += 1
        flags = {k: np.array([False]) for k in ("is_collision", "out_of_lane", "destination_reached", "time_exceeded")}
        cause = self.terminal_at.get(self.t)
        if cause:
            flags[cause] = np.array([True])
        info = {**flags, "speed_norm": 1.5, "num_completed": 0}
        is_terminal = cause is not None and self.report_terminal
        return {VECTOR_KEY: np.full(VECTOR_DIM, self.t, np.float32)}, 0.5, is_terminal, info

    def close(self) -> None:
        self.closed = True

    @property
    def unwrapped(self):
        return self

    def get_action_from_control(self, control):
        # The stub's "control" is already the native [acc, steer]; the carla conversion is
        # CarlaBaseEnv's and needs carla.
        return np.asarray(control, np.float32)


class _StubExpert:
    def __init__(self, stub: _StubCarDreamer) -> None:
        self.stub = stub

    def run_step(self):
        return [1.5, -0.25 * self.stub.t]


class _StubCarDreamerWithDistance(_StubCarDreamer):
    def step(self, action):
        obs, reward, is_terminal, info = super().step(action)
        return obs, reward, is_terminal, {**info, "wpt_dis": 0.1 * self.t}


def test_action_normalization_inverts_native_rescaling(wrapped) -> None:
    env, stub = wrapped
    action = env.action_from_control([1.5, -0.25])
    np.testing.assert_allclose(action, [0.5, -0.25], atol=1e-6)
    env.reset()
    env.step(action)
    np.testing.assert_allclose(stub.actions[-1], [1.5, -0.25], atol=1e-6)


@pytest.mark.parametrize(("cause", "last_done"), [("destination_reached", 1.0), ("time_exceeded", 0.0)])
def test_collected_dataset_loads_in_dipawm(tmp_path, cause, last_done) -> None:
    pytest.importorskip("dipawm")
    from dipawm.data import load_offline_episodes

    from dipawm_integration.collect_offline import collect_episode, save_dataset

    stub = _StubCarDreamerWithDistance()
    stub.terminal_at = {3: cause}
    env = CarDreamerEnv(stub)
    episode, summary = collect_episode(env, lambda: _StubExpert(stub), seed=0)
    assert summary["ended_by"] == [cause] and summary["steps"] == 3
    assert summary["max_waypoint_distance"] == pytest.approx(0.3)

    path = tmp_path / "data.pt"
    save_dataset([episode, episode], path)
    loaded = load_offline_episodes(path)
    assert len(loaded) == 2 and not (tmp_path / "data.pt.partial").exists()
    first = loaded[0]
    assert first.states.shape == (4, VECTOR_DIM) and first.actions.shape == (3, 2)
    assert first.states[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    # The recorded action at step t is the one applied at step t.
    np.testing.assert_allclose(first.actions[:, 1], [0.0, -0.25, -0.5], atol=1e-6)
    np.testing.assert_allclose([a[1] for a in stub.actions], [0.0, -0.25, -0.5], atol=1e-6)
    assert first.dones.tolist() == [0.0, 0.0, last_done]
    assert first.rewards.tolist() == [0.5, 0.5, 0.5]


@pytest.fixture
def wrapped():
    stub = _StubCarDreamer()
    return CarDreamerEnv(stub), stub


def test_spaces_and_action_rescaling(wrapped) -> None:
    env, stub = wrapped
    assert env.observation_space.shape == (VECTOR_DIM,)
    assert env.action_space.shape == (2,) and env.action_space.low.min() == -1.0
    obs, info = env.reset(seed=3)
    assert obs.dtype == np.float32 and obs.shape == (VECTOR_DIM,) and info == {}
    env.step(np.array([1.0, -1.0], np.float32))
    env.step(np.array([0.0, 0.5], np.float32))
    assert stub.actions[0].dtype == np.float32
    np.testing.assert_allclose(stub.actions[0], [3.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(stub.actions[1], [0.0, 0.5], atol=1e-6)
    with pytest.raises(ValueError):
        env.step(np.array([1.5, 0.0], np.float32))
    with pytest.raises(ValueError):
        env.step(np.zeros(3, np.float32))
    env.close()
    assert stub.closed


@pytest.mark.parametrize(
    ("cause", "terminated", "truncated"),
    [("is_collision", True, False), ("out_of_lane", True, False),
     ("destination_reached", True, False), ("time_exceeded", False, True)],
)
def test_terminal_vs_truncation(wrapped, cause, terminated, truncated) -> None:
    env, stub = wrapped
    stub.terminal_at = {2: cause}
    env.reset()
    _, _, term, trunc, info = env.step(np.zeros(2, np.float32))
    assert (term, trunc) == (False, False)
    _, reward, term, trunc, info = env.step(np.zeros(2, np.float32))
    assert (term, trunc) == (terminated, truncated)
    assert reward == 0.5 and info[cause] is True


def test_disagreement_with_cardreamer_terminal_raises(wrapped) -> None:
    # A terminal condition CarDreamer ends on but the wrapper does not know (or vice versa).
    env, stub = wrapped
    stub.terminal_at = {1: "is_collision"}
    stub.report_terminal = False
    env.reset()
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2, np.float32))
