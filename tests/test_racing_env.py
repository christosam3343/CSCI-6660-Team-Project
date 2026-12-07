import numpy as np
import pytest

from config import TRACK_SEED
from environment.racing_env import RacingEnv


def test_environment_reset():

    env = RacingEnv()

    try:
        state, info = env.reset()

        assert state.shape == (5,)
        assert env.observation_space.contains(state)
        assert info["track_seed"] == TRACK_SEED
        assert info["steps"] == 0
        assert info["total_reward"] == 0.0

    finally:
        env.close()


def test_environment_step():

    env = RacingEnv()

    try:
        env.reset()

        state, reward, terminated, truncated, info = (
            env.step(3)
        )

        assert env.observation_space.contains(state)
        assert isinstance(reward, float)
        assert info["steps"] == 1
        assert info["elapsed_time"] == pytest.approx(0.02)
        assert "off_track" in info
        assert "valid_lap" in info
        assert "track_completion" in info
        assert "original_reward" in info

    finally:
        env.close()


def test_reset_consistency():

    env = RacingEnv()

    try:
        first_state, _ = env.reset()

        for _ in range(20):
            env.step(3)

        second_state, info = env.reset()

        np.testing.assert_allclose(
            first_state,
            second_state,
            atol=1e-6
        )

        assert env.reward_tracker.steps == 0
        assert env.reward_tracker.total_reward == 0.0

    finally:
        env.close()


def test_episode_time_limit():

    env = RacingEnv(max_episode_steps=3)

    try:
        env.reset()

        for _ in range(3):
            _, _, terminated, truncated, info = (
                env.step(0)
            )

        assert truncated is True
        assert terminated is False
        assert info["timed_out"] is True
        assert info["steps"] == 3

    finally:
        env.close()


def test_step_after_episode_ends():

    env = RacingEnv(max_episode_steps=1)

    try:
        env.reset()
        env.step(0)

        with pytest.raises(RuntimeError):
            env.step(0)

    finally:
        env.close()


def test_different_track_seed_rejected():

    env = RacingEnv()

    try:
        with pytest.raises(ValueError):
            env.reset(seed=TRACK_SEED + 1)

    finally:
        env.close()


def test_starting_position_within_track_limit():

    env = RacingEnv()

    try:
        env.reset()

        assert not env.is_beyond_track_limit()

    finally:
        env.close()


def test_off_track_limit_termination():

    env = RacingEnv()

    try:
        env.reset()

        # Accelerate without steering until failure
        for _ in range(3000):

            state, reward, terminated, truncated, info = (
                env.step(3)
            )

            if terminated or truncated:
                break

        assert terminated is True
        assert info["track_limit_exceeded"] is True
        assert info["crashed"] is True
        assert info["valid_lap"] is False
        assert reward == pytest.approx(-10.0)

    finally:
        env.close()