import math
import numpy as np

from gymnasium.envs.box2d.car_racing import TRACK_WIDTH

from config import (
    SPEED_NORMALIZER,
    CURVATURE_LOOKAHEAD
)

from environment.track import get_track_coordinates


def wrap_angle(angle):
    """Keep an angle between -pi and pi."""
    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


def extract_state(env):
    """Extract five normalized numerical racing features."""

    car = env.unwrapped.car

    # Current vehicle position and velocity
    position = np.array(
        car.hull.position,
        dtype=np.float64
    )

    velocity = np.array(
        car.hull.linearVelocity,
        dtype=np.float64
    )

    # Complete track centerline
    track = get_track_coordinates(env)

    # Find the closest point on the track centerline
    segment_vectors = np.roll(track, -1, axis=0) - track

    segment_lengths_squared = np.sum(
        segment_vectors ** 2,
        axis=1
    )

    relative_positions = position - track

    projection = np.sum(
        relative_positions * segment_vectors,
        axis=1
    ) / np.maximum(segment_lengths_squared, 1e-8)

    projection = np.clip(projection, 0, 1)

    closest_points = (
        track + projection[:, None] * segment_vectors
    )

    distances = np.linalg.norm(
        closest_points - position,
        axis=1
    )

    index = int(np.argmin(distances))

    # Current track direction
    direction = segment_vectors[index]

    track_heading = math.atan2(
        direction[1],
        direction[0]
    )

    # 1. Speed
    raw_speed = np.linalg.norm(velocity)

    speed = np.clip(
        raw_speed / SPEED_NORMALIZER,
        0,
        1
    )

    # 2. Heading error
    forward = car.hull.GetWorldVector((0, 1))

    car_heading = math.atan2(
        forward[1],
        forward[0]
    )

    heading_error = (
        wrap_angle(car_heading - track_heading)
        / math.pi
    )

    # 3. Signed track offset
    right_vector = np.array([
        math.sin(track_heading),
        -math.cos(track_heading)
    ])

    raw_offset = np.dot(
        position - closest_points[index],
        right_vector
    )

    track_offset = np.clip(
        raw_offset / TRACK_WIDTH,
        -1,
        1
    )

    # 4. Upcoming curvature
    future_index = (
        index + CURVATURE_LOOKAHEAD
    ) % len(track)

    future_direction = segment_vectors[future_index]

    future_heading = math.atan2(
        future_direction[1],
        future_direction[0]
    )

    upcoming_curvature = np.clip(
        wrap_angle(future_heading - track_heading)
        / (math.pi / 2),
        -1,
        1
    )

    # 5. Boundary proximity
    boundary_proximity = np.clip(
        abs(raw_offset) / TRACK_WIDTH,
        0,
        1
    )

    # Shared state vector
    return np.array([
        speed,
        heading_error,
        track_offset,
        upcoming_curvature,
        boundary_proximity
    ], dtype=np.float32)
