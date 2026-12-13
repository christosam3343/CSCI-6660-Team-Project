from dataclasses import dataclass


@dataclass(frozen=True)
class RewardShapingConfig:

    heading_penalty: float = 0.02

    offset_penalty: float = 0.01

    stationary_penalty: float = 0.02

    stationary_speed_threshold: float = 0.005

    stationary_grace_steps: int = 25


class RewardShaper:
    """Additional reward feedback used only during training."""

    def __init__(self, config=None):

        self.config = config if config is not None else RewardShapingConfig()

        self.stationary_steps = 0

    def reset(self):
        """Clear episode-specific shaping information."""

        self.stationary_steps = 0

    def adjustment(self, next_state):
        """Calculate the additional training reward."""

        speed = float(next_state[0])
        heading_error = float(next_state[1])
        track_offset = float(next_state[2])

        cfg = self.config

        # Penalize poor heading alignment
        heading_cost = cfg.heading_penalty * abs(heading_error)

        # Penalize distance from the centerline
        offset_cost = cfg.offset_penalty * abs(track_offset)

        # Track consecutive stationary steps
        if speed <= cfg.stationary_speed_threshold:

            self.stationary_steps += 1

        else:

            self.stationary_steps = 0

        # Penalize prolonged stationary behavior
        stationary_cost = 0.0

        if self.stationary_steps >= cfg.stationary_grace_steps:

            stationary_cost = cfg.stationary_penalty

        return -(heading_cost + offset_cost + stationary_cost)
