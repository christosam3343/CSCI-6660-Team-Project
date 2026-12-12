import math

import numpy as np
import pytest

from config import (
    FINISH_LINE_ROWS,
    FINISH_LINE_COLUMNS,
    FINISH_LINE_WIDTH_SCALE,
    MAX_EPISODE_STEPS,
)

from gymnasium.envs.box2d.car_racing import TRACK_WIDTH

from environment.racing_env import RacingEnv
from agents.waypoint_baseline import WaypointBaseline


@pytest.fixture
def env():

    racing_env = RacingEnv(track_seed=42)

    racing_env.reset()

    try:
        yield racing_env

    finally:
        racing_env.close()


def get_test_geometry(env):

    _, beta, x, y = env.unwrapped.track[0]

    center = np.array([x, y], dtype=np.float64)

    forward = np.array([-math.sin(beta), math.cos(beta)])

    lateral = np.array([math.cos(beta), math.sin(beta)])

    half_width = TRACK_WIDTH * FINISH_LINE_WIDTH_SCALE

    cell_length = 2 * half_width / FINISH_LINE_COLUMNS

    half_length = FINISH_LINE_ROWS * cell_length / 2

    edge = center - forward * half_length

    hull = env.unwrapped.car.hull

    front_extent = max(
        vertex[1] for fixture in hull.fixtures for vertex in fixture.shape.vertices
    )

    contact_center = edge - forward * front_extent

    return contact_center, forward, lateral, beta


def test_forward_finish_contact(env):

    center, forward, lateral, angle = get_test_geometry(env)

    previous_position = center - forward * 0.5
    current_position = center + forward * 0.5

    result = env.get_finish_crossing(previous_position, current_position, angle, angle)

    assert result is not None

    np.testing.assert_allclose(result, center, atol=1e-5)


def test_no_premature_finish(env):

    center, forward, lateral, angle = get_test_geometry(env)

    previous_position = center - forward * 2.0
    current_position = center - forward * 0.5

    result = env.get_finish_crossing(previous_position, current_position, angle, angle)

    assert result is None


def test_reverse_finish_crossing(env):

    center, forward, lateral, angle = get_test_geometry(env)

    previous_position = center + forward * 0.5
    current_position = center - forward * 0.5

    result = env.get_finish_crossing(previous_position, current_position, angle, angle)

    assert result is None


def test_finish_outside_road(env):

    center, forward, lateral, angle = get_test_geometry(env)

    outside_center = center + lateral * TRACK_WIDTH * 3

    previous_position = outside_center - forward * 0.5

    current_position = outside_center + forward * 0.5

    result = env.get_finish_crossing(previous_position, current_position, angle, angle)

    assert result is None


def test_incomplete_coverage_prevents_finish(env, monkeypatch):

    def unexpected_finish_check(*args, **kwargs):

        pytest.fail("Finish detection attempted before full coverage")

    monkeypatch.setattr(env, "get_finish_crossing", unexpected_finish_check)

    state, reward, terminated, truncated, info = env.step(3)

    assert info["track_completion"] < 1.0

    assert not terminated
    assert not truncated
    assert not info["valid_lap"]


@pytest.mark.parametrize("track_seed", [42, 43, 44])
def test_autonomous_finish_contact(track_seed):

    env = RacingEnv(track_seed=track_seed)

    agent = WaypointBaseline()

    agent.bind_environment(env)

    try:

        state, info = env.reset()

        terminated = False
        truncated = False

        for _ in range(MAX_EPISODE_STEPS):

            action = agent.select_action(state, epsilon=0.0)

            state, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                break

        assert terminated
        assert not truncated

        assert info["valid_lap"]
        assert info["track_completion"] == 1.0
        assert info["off_track_events"] == 0

        assert not info["crashed"]
        assert not info["timed_out"]

        assert info.get("finish_position") is not None

        finish_position = np.asarray(info["finish_position"])

        assert finish_position.shape == (2,)
        assert np.all(np.isfinite(finish_position))

        _, beta, x, y = env.unwrapped.track[0]

        forward = np.array([-math.sin(beta), math.cos(beta)])

        finish_center = np.array([x, y])

        # The car's center must remain behind the line
        distance = np.dot(finish_position - finish_center, forward)

        assert distance < 0

    finally:

        env.close()
