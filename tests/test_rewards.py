import pytest

from types import SimpleNamespace

from environment.rewards import RewardTracker
from environment.track import (
    create_environment,
    reset_track
)


def make_test_environment():
    """Create a simulated environment for reward tests."""

    wheels = [
        SimpleNamespace(tiles={1})
        for _ in range(4)
    ]

    return SimpleNamespace(
        unwrapped=SimpleNamespace(
            tile_visited_count=0,
            track=[None] * 100,
            car=SimpleNamespace(wheels=wheels)
        )
    )


def test_time_penalty():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    reward, stats = tracker.update(
        env, False, False, {}
    )

    assert reward == pytest.approx(-0.01)


def test_progress_reward():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    env.unwrapped.tile_visited_count = 1

    reward, stats = tracker.update(
        env, False, False, {}
    )

    assert reward == pytest.approx(0.99)


def test_off_track_penalty():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    for wheel in env.unwrapped.car.wheels:
        wheel.tiles.clear()

    reward, stats = tracker.update(
        env, False, False, {}
    )

    assert reward == pytest.approx(-0.21)
    assert stats["off_track"] is True
    assert stats["off_track_events"] == 1


def test_continuous_off_track_event():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    for wheel in env.unwrapped.car.wheels:
        wheel.tiles.clear()

    for _ in range(5):
        reward, stats = tracker.update(
            env, False, False, {}
        )

    assert stats["off_track_steps"] == 5
    assert stats["off_track_events"] == 1


def test_valid_lap():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    reward, stats = tracker.update(
        env, True, False,
        {"lap_finished": True}
    )

    assert reward == pytest.approx(4.99)
    assert stats["valid_lap"] is True
    assert stats["lap_time"] is not None


def test_invalid_lap():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    # Leave the track
    for wheel in env.unwrapped.car.wheels:
        wheel.tiles.clear()

    tracker.update(env, False, False, {})

    # Return to the track
    for wheel in env.unwrapped.car.wheels:
        wheel.tiles.add(1)

    reward, stats = tracker.update(
        env, True, False,
        {"lap_finished": True}
    )

    assert stats["lap_finished"] is True
    assert stats["valid_lap"] is False
    assert stats["lap_time"] is None
    assert reward == pytest.approx(-0.01)


def test_crash_penalty():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    reward, stats = tracker.update(
        env, True, False,
        {"lap_finished": False}
    )

    assert reward == pytest.approx(-10.0)
    assert stats["crashed"] is True


def test_timeout():
    env = make_test_environment()

    tracker = RewardTracker()
    tracker.reset(env)

    reward, stats = tracker.update(
        env, False, True, {}
    )

    assert stats["timed_out"] is True
    assert stats["valid_lap"] is False
    assert stats["crashed"] is False


def test_reward_tracker_with_real_environment():

    env = create_environment()

    try:
        reset_track(env)

        tracker = RewardTracker()
        tracker.reset(env)

        assert not tracker.is_off_track(env)

        _, _, terminated, truncated, info = env.step(3)

        reward, stats = tracker.update(
            env, terminated, truncated, info
        )

        assert isinstance(reward, float)
        assert stats["steps"] == 1
        assert stats["elapsed_time"] == pytest.approx(0.02)

    finally:
        env.close()