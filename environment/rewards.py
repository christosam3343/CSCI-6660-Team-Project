from gymnasium.envs.box2d.car_racing import FPS

from config import (
    REWARD_SCALE,
    OFF_TRACK_PENALTY,
    VALID_LAP_BONUS,
    CRASH_PENALTY
)


class RewardTracker:
    """Manage shared rewards and episode statistics."""

    def __init__(self):
        self.steps = 0
        self.previous_tiles = 0
        self.total_tiles = 0
        self.off_track_steps = 0
        self.off_track_events = 0
        self.was_off_track = False
        self.total_reward = 0.0

    def reset(self, env):
        """Reset statistics at the beginning of an episode."""

        self.steps = 0

        self.previous_tiles = (
            env.unwrapped.tile_visited_count
        )

        self.total_tiles = len(env.unwrapped.track)

        self.off_track_steps = 0
        self.off_track_events = 0
        self.was_off_track = False
        self.total_reward = 0.0

    def is_off_track(self, env):
        """Check whether all four wheels are off the road."""

        wheels = env.unwrapped.car.wheels

        return not any(
            wheel.tiles for wheel in wheels
        )

    def update(self, env, terminated, truncated, info):
        """Calculate reward and update episode statistics."""

        self.steps += 1

        # 1. Progress reward
        current_tiles = env.unwrapped.tile_visited_count

        new_tiles = max(
            0,
            current_tiles - self.previous_tiles
        )

        self.previous_tiles = current_tiles

        progress_reward = (
            1000.0 / self.total_tiles
        ) * new_tiles

        # 2. Time penalty
        reward = (
            progress_reward - 0.1
        ) * REWARD_SCALE

        # 3. Off-track penalty
        off_track = self.is_off_track(env)

        if off_track:
            reward += OFF_TRACK_PENALTY
            self.off_track_steps += 1

            if not self.was_off_track:
                self.off_track_events += 1

        self.was_off_track = off_track

        # 4. Lap completion and terminal failure
        lap_finished = bool(
            terminated
            and info.get("lap_finished", False)
        )

        crashed = bool(
            terminated and not lap_finished
        )

        valid_lap = (
            lap_finished
            and self.off_track_events == 0
        )

        # 5. Terminal rewards
        if crashed:
            reward = CRASH_PENALTY

        elif valid_lap:
            reward += VALID_LAP_BONUS

        self.total_reward += reward

        # 6. Evaluation statistics
        statistics = {
            "steps": self.steps,
            "elapsed_time": self.steps / FPS,
            "tiles_visited": current_tiles,
            "track_completion": (
                current_tiles / self.total_tiles
            ),
            "off_track": off_track,
            "off_track_steps": self.off_track_steps,
            "off_track_events": self.off_track_events,
            "lap_finished": lap_finished,
            "valid_lap": valid_lap,
            "lap_time": (
                self.steps / FPS if valid_lap else None
            ),
            "crashed": crashed,
            "timed_out": bool(
                truncated and not terminated
            ),
            "step_reward": reward,
            "total_reward": self.total_reward
        }

        return float(reward), statistics