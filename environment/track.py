import gymnasium as gym
import numpy as np

from config import (
    ENV_NAME,
    TRACK_SEED,
    CONTINUOUS,
    DOMAIN_RANDOMIZE,
    MAX_EPISODE_STEPS
)


def create_environment(
    render_mode=None,
    max_episode_steps=MAX_EPISODE_STEPS
):
    """Create the shared racing environment."""

    return gym.make(
        ENV_NAME,
        render_mode=render_mode,
        continuous=CONTINUOUS,
        domain_randomize=DOMAIN_RANDOMIZE,
        max_episode_steps=max_episode_steps
    )


def reset_track(env):
    """Reset using the fixed track seed."""

    return env.reset(seed=TRACK_SEED)


def get_track_geometry(env):
    """Return a copy of the complete track geometry."""

    return np.array(
        env.unwrapped.track,
        dtype=np.float64
    )


def get_track_coordinates(env):
    """Return the track centerline coordinates."""

    return get_track_geometry(env)[:, 2:4]
