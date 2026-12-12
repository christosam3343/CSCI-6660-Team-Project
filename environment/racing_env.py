import gymnasium as gym
import numpy as np

from config import TRACK_SEED, MAX_EPISODE_STEPS
from config import FINISH_LINE_ROWS, FINISH_LINE_COLUMNS, FINISH_LINE_WIDTH_SCALE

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
        skip_pixel_observations=SKIP_PIXEL_OBSERVATIONS,
        track_seed=TRACK_SEED,
    ):

        env = create_environment(render_mode=None, max_episode_steps=max_episode_steps)
        super().__init__(env)
        self.track_seed = int(track_seed)
        # Skip unused Gymnasium RGB observations
        if skip_pixel_observations:

            original_render = env.unwrapped._render

            def fast_render(mode):
                if mode == "state_pixels":
                    return np.zeros((96, 96, 3), dtype=np.uint8)

                return original_render(mode)

            env.unwrapped._render = fast_render
        self.reward_tracker = RewardTracker()

        # Numerical observations instead of RGB images
        self.observation_space = gym.spaces.Box(
            low=np.array([0, -1, -1, -1, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )

        self.episode_finished = True

    def reset(self, *, seed=None, options=None):
        """Start a new episode on the fixed track."""

        if seed is not None and seed != self.track_seed:
            raise ValueError(f"Track seed must remain {self.track_seed}")

        _, info = self.env.reset(seed=self.track_seed, options=options)

        self.reward_tracker.reset(self.env)

        self.episode_finished = False

        state = extract_state(self.env)

        info = dict(info)

        info.update(
            {
                "track_seed": self.track_seed,
                "steps": 0,
                "elapsed_time": 0.0,
                "total_reward": 0.0,
            }
        )

        return state, info

    def is_beyond_track_limit(self):
        # Check whether the car is too far from the road.

        position = np.array(self.unwrapped.car.hull.position, dtype=np.float64)

        track = get_track_coordinates(self)

        # Find the closest point on any track segment
        segments = np.roll(track, -1, axis=0) - track

        lengths_squared = np.sum(segments**2, axis=1)

        relative_positions = position - track

        projection = np.sum(relative_positions * segments, axis=1) / np.maximum(
            lengths_squared, 1e-8
        )

        projection = np.clip(projection, 0, 1)

        closest_points = track + projection[:, None] * segments

        distances = np.linalg.norm(closest_points - position, axis=1)

        distance = float(np.min(distances))

        maximum_distance = TRACK_WIDTH + MAX_OFF_TRACK_DISTANCE

        return distance > maximum_distance

    def get_finish_crossing(
        self, previous_position, current_position, previous_angle, current_angle
    ):
        """Detect when the front of the car touches the finish line."""

        _, beta, x, y = self.unwrapped.track[0]

        finish_center = np.array([x, y], dtype=np.float64)

        lateral = np.array([np.cos(beta), np.sin(beta)])

        forward = np.array([-np.sin(beta), np.cos(beta)])

        # Calculate the leading edge of the checkered strip
        half_width = TRACK_WIDTH * FINISH_LINE_WIDTH_SCALE

        cell_length = 2 * half_width / FINISH_LINE_COLUMNS

        half_length = FINISH_LINE_ROWS * cell_length / 2

        finish_edge = finish_center - forward * half_length

        # Obtain the physical vertices of the car's body
        hull = self.unwrapped.car.hull

        vertices = np.array(
            [
                (vertex[0], vertex[1])
                for fixture in hull.fixtures
                for vertex in fixture.shape.vertices
            ],
            dtype=np.float64,
        )

        def front_point(position, angle):

            rotation = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )

            world_points = vertices @ rotation.T + position

            projections = (world_points - finish_edge) @ forward

            return world_points[np.argmax(projections)]

        previous_front = front_point(previous_position, previous_angle)

        current_front = front_point(current_position, current_angle)

        previous_distance = np.dot(previous_front - finish_edge, forward)

        current_distance = np.dot(current_front - finish_edge, forward)

        # Detect forward contact with the finish line
        if previous_distance < 0 <= current_distance:

            fraction = -previous_distance / (current_distance - previous_distance)

            crossing_point = previous_front + fraction * (
                current_front - previous_front
            )

            lateral_distance = np.dot(crossing_point - finish_center, lateral)

            # Contact must occur within the physical road
            if abs(lateral_distance) <= TRACK_WIDTH:

                # Interpolate the center of the car
                return previous_position + fraction * (
                    current_position - previous_position
                )

        return None

    def step(self, action):
        """Execute an action and return learning feedback."""

        if self.episode_finished:
            raise RuntimeError("Reset the environment before stepping.")
        previous_position = np.array(self.unwrapped.car.hull.position, dtype=np.float64)
        previous_angle = float(self.unwrapped.car.hull.angle)
        _, original_reward, terminated, truncated, info = self.env.step(action)
        current_position = np.array(self.unwrapped.car.hull.position, dtype=np.float64)
        current_angle = float(self.unwrapped.car.hull.angle)

        # Extract the updated numerical state
        next_state = extract_state(self.env)
        info = dict(info)

        # Preserve genuine Gymnasium crashes
        native_failure = terminated and not info.get("lap_finished", False)

        track_limit_exceeded = self.is_beyond_track_limit()

        info["track_limit_exceeded"] = track_limit_exceeded

        # Check whether every road tile has been visited
        full_coverage = self.unwrapped.tile_visited_count >= len(self.unwrapped.track)

        finish_position = None

        if full_coverage:
            finish_position = self.get_finish_crossing(
                previous_position, current_position, previous_angle, current_angle
            )

        # Determine the actual episode outcome
        if native_failure or track_limit_exceeded:

            terminated = True
            info["lap_finished"] = False

        elif finish_position is not None:

            terminated = True
            info["lap_finished"] = True

            info["finish_position"] = tuple(float(value) for value in finish_position)

        else:

            # Ignore premature Gymnasium lap termination
            terminated = False
            info["lap_finished"] = False

        # Calculate our shared reward and statistics
        reward, statistics = self.reward_tracker.update(
            self.env, terminated, truncated, info
        )

        # Combine original and custom information
        info = dict(info)
        info.update(statistics)

        info["original_reward"] = float(original_reward)

        info["track_seed"] = self.track_seed

        self.episode_finished = terminated or truncated

        return (next_state, reward, terminated, truncated, info)
