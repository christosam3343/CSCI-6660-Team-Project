"""Observation transformations for dynamics-aware tabular Q-learning."""

import numpy as np

from config import STATE_SIZE


def build_dynamics_state(state, previous_state=None):
    """Replace boundary proximity with signed track-offset change.

    Both observations must come from consecutive physics steps
    within the same episode.

    At an episode reset, the offset change is initialized to zero.

    The original environment observation is never modified.
    """

    current = np.asarray(state, dtype=np.float64)

    if current.shape != (STATE_SIZE,):

        raise ValueError(
            f"Expected state shape ({STATE_SIZE},), " f"got {current.shape}"
        )

    if not np.all(np.isfinite(current)):

        raise ValueError("State contains non-finite values")

    # Copy the observation to preserve the shared environment state.
    transformed = current.copy()

    if previous_state is None:

        offset_change = 0.0

    else:

        previous = np.asarray(previous_state, dtype=np.float64)

        if previous.shape != (STATE_SIZE,):

            raise ValueError(
                f"Expected previous state shape ({STATE_SIZE},), "
                f"got {previous.shape}"
            )

        if not np.all(np.isfinite(previous)):

            raise ValueError("Previous state contains non-finite values")

        # Positive values indicate rightward movement.
        # Negative values indicate leftward movement.
        offset_change = current[2] - previous[2]

    # Replace redundant boundary proximity.
    transformed[4] = offset_change

    return transformed
