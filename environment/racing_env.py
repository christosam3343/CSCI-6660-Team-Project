import gymnasium as gym
import numpy as np

from config import (
    TRACK_SEED,
    MAX_EPISODE_STEPS
)

from environment.track import create_environment
from environment.state_features import extract_state
from environment.rewards import RewardTracker
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
from environment.track import get_track_coordinates
from config import MAX_OFF_TRACK_DISTANCE
from config import SKIP_PIXEL_OBSERVATIONS

class RacingEnv(gym.Wrapper):
    """Shared environment for both learning agents."""

    def __init__(
        self,
        max_episode_steps=MAX_EPISODE_STEPS,
        skip_pixel_observations=SKIP_PIXEL_OBSERVATIONS
    ):

        env = create_environment(
            render_mode=None,
            max_episode_steps=max_episode_steps
        )

        super().__init__(env)
        # Skip unused Gymnasium RGB observations
        if skip_pixel_observations:

            original_render = env.unwrapped._render

            def fast_render(mode):
                if mode == "state_pixels":
                    return np.zeros(
                        (96, 96, 3),
                        dtype=np.uint8
                    )

                return original_render(mode)

            env.unwrapped._render = fast_render
        self.reward_tracker = RewardTracker()

        # Numerical observations instead of RGB images
        self.observation_space = gym.spaces.Box(
            low=np.array(
                [0, -1, -1, -1, 0],
                dtype=np.float32
            ),
            high=np.array(
                [1, 1, 1, 1, 1],
                dtype=np.float32
            ),
            dtype=np.float32
        )

        self.episode_finished = True

    def reset(self, *, seed=None, options=None):
        """Start a new episode on the fixed track."""

        if seed is not None and seed != TRACK_SEED:
            raise ValueError(
                f"Track seed must remain {TRACK_SEED}"
            )

        _, info = self.env.reset(
            seed=TRACK_SEED,
            options=options
        )

        self.reward_tracker.reset(self.env)

        self.episode_finished = False

        state = extract_state(self.env)

        info = dict(info)

        info.update({
            "track_seed": TRACK_SEED,
            "steps": 0,
            "elapsed_time": 0.0,
            "total_reward": 0.0
        })

        return state, info

    def is_beyond_track_limit(self):
        #Check whether the car is too far from the road.

        position = np.array(
            self.unwrapped.car.hull.position,
            dtype=np.float64
        )

        track = get_track_coordinates(self)

        # Find the closest point on any track segment
        segments = np.roll(track, -1, axis=0) - track

        lengths_squared = np.sum(
            segments ** 2,
            axis=1
        )

        relative_positions = position - track

        projection = np.sum(
            relative_positions * segments,
            axis=1
        ) / np.maximum(lengths_squared, 1e-8)

        projection = np.clip(projection, 0, 1)

        closest_points = (
            track + projection[:, None] * segments
        )

        distances = np.linalg.norm(
            closest_points - position,
            axis=1
        )

        distance = float(np.min(distances))

        maximum_distance = (
            TRACK_WIDTH + MAX_OFF_TRACK_DISTANCE
        )

        return distance > maximum_distance


    def step(self, action):
        """Execute an action and return learning feedback."""

        if self.episode_finished:
            raise RuntimeError(
                "Reset the environment before stepping."
            )

        (
            _,
            original_reward,
            terminated,
            truncated,
            info
        ) = self.env.step(action)

        # Extract the updated numerical state
        next_state = extract_state(self.env)
        # Terminate if the car travels too far off-track
        info = dict(info)

        track_limit_exceeded = self.is_beyond_track_limit()

        info["track_limit_exceeded"] = track_limit_exceeded

        if track_limit_exceeded:
            terminated = True
            info["lap_finished"] = False


        # Calculate our shared reward and statistics
        reward, statistics = self.reward_tracker.update(
            self.env,
            terminated,
            truncated,
            info
        )

        # Combine original and custom information
        info = dict(info)
        info.update(statistics)

        info["original_reward"] = float(
            original_reward
        )

        info["track_seed"] = TRACK_SEED

        self.episode_finished = (
            terminated or truncated
        )

        return (
            next_state,
            reward,
            terminated,
            truncated,
            info
        )
