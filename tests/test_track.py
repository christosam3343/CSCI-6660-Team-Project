import numpy as np

from environment.track import (
    create_environment,
    reset_track,
    get_track_geometry
)


def test_fixed_track():
    env = create_environment()

    try:
        reset_track(env)
        original_track = get_track_geometry(env)

        assert len(original_track) > 0

        for _ in range(5):
            reset_track(env)
            current_track = get_track_geometry(env)

            np.testing.assert_array_equal(
                original_track,
                current_track
            )

    finally:
        env.close()


def test_identical_environments():
    env1 = create_environment()
    env2 = create_environment()

    try:
        reset_track(env1)
        reset_track(env2)

        np.testing.assert_array_equal(
            get_track_geometry(env1),
            get_track_geometry(env2)
        )

    finally:
        env1.close()
        env2.close()
