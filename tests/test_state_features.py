import numpy as np
import math
import pytest

from environment.track import (
    create_environment,
    reset_track
)

from environment.state_features import extract_state


def test_state_shape_and_range():

    env = create_environment()

    try:
        reset_track(env)

        state = extract_state(env)

        assert state.shape == (5,)
        assert state.dtype == np.float32
        assert np.all(np.isfinite(state))

        assert 0 <= state[0] <= 1
        assert -1 <= state[1] <= 1
        assert -1 <= state[2] <= 1
        assert -1 <= state[3] <= 1
        assert 0 <= state[4] <= 1

    finally:
        env.close()


def test_state_changes_during_acceleration():

    env = create_environment()

    try:
        reset_track(env)

        initial_state = extract_state(env)

        for _ in range(30):
            env.step(3)

        updated_state = extract_state(env)

        assert updated_state[0] > initial_state[0]

    finally:
        env.close()


def test_initial_state_consistency():

    env = create_environment()

    try:
        reset_track(env)
        first_state = extract_state(env)

        reset_track(env)
        second_state = extract_state(env)

        np.testing.assert_allclose(
            first_state,
            second_state,
            atol=1e-6
        )

    finally:
        env.close()

def test_initial_heading_alignment():

    env = create_environment()

    try:
        reset_track(env)

        state = extract_state(env)

        # Car should initially face along the track
        assert abs(state[1]) < 0.1

        # Car should start near the centerline
        assert abs(state[2]) < 0.1

    finally:
        env.close()


def test_heading_error_direction():

    env = create_environment()

    try:
        reset_track(env)

        hull = env.unwrapped.car.hull
        original_angle = hull.angle

        # Rotate left by 30 degrees
        hull.angle = original_angle + math.pi / 6

        left_state = extract_state(env)

        # Rotate right by 30 degrees
        hull.angle = original_angle - math.pi / 6

        right_state = extract_state(env)

        assert left_state[1] > 0
        assert right_state[1] < 0

    finally:
        env.close()