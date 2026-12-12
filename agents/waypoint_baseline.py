import math
import numpy as np


class WaypointBaseline:

    def __init__(
        self,
        lookahead=5,
        straight_speed=35.0,
        corner_speed=22.0,
        steering_deadband=0.055,
    ):

        if lookahead < 1 or not 0 < corner_speed <= straight_speed:
            raise ValueError("Invalid controller parameters")

        self.lookahead = int(lookahead)
        self.straight_speed = float(straight_speed)
        self.corner_speed = float(corner_speed)
        self.steering_deadband = float(steering_deadband)

        self.env = None

    def bind_environment(self, env):
        """Connect the controller to the racing environment."""

        self.env = env

    def select_action(self, state, epsilon=0.0):

        if self.env is None:
            raise RuntimeError("Bind the racing environment first")

        raw = self.env.unwrapped
        car = raw.car.hull

        track = np.asarray(raw.track, dtype=float)[:, 2:4]

        pos = np.asarray(car.position, dtype=float)

        # Calculate track segments
        segments = np.roll(track, -1, axis=0) - track

        relative = pos - track

        # Find the closest point on each segment
        t = np.clip(
            np.sum(relative * segments, axis=1)
            / np.maximum(np.sum(segments * segments, axis=1), 1e-8),
            0,
            1,
        )

        nearest = track + t[:, None] * segments

        # Find the nearest track segment
        index = int(np.argmin(np.sum((nearest - pos) ** 2, axis=1)))

        # Select a waypoint ahead of the car
        target = track[(index + self.lookahead + 1) % len(track)]

        direction = target - pos

        # Determine the car's forward direction
        forward = np.asarray(car.GetWorldVector((0, 1)), dtype=float)

        # Calculate signed heading error
        cross = forward[0] * direction[1] - forward[1] * direction[0]

        error = math.atan2(cross, float(np.dot(forward, direction)))

        # Calculate current vehicle speed
        speed = float(np.linalg.norm(car.linearVelocity))

        # Determine corner severity
        severity = min(1.0, max(abs(float(state[3])), abs(error) / 0.5))

        # Adjust target speed according to the corner
        target_speed = self.straight_speed - severity * (
            self.straight_speed - self.corner_speed
        )

        # Brake if travelling too fast
        if speed > target_speed + 2.0:
            return 4

        # Accelerate from rest
        if speed < 5.0:
            return 3

        # Reduce steering oscillation
        correction = error - 0.10 * float(car.angularVelocity)

        # Steer left
        if correction > self.steering_deadband:
            return 2

        # Steer right
        if correction < -self.steering_deadband:
            return 1

        # Accelerate if below target speed
        if speed < target_speed:
            return 3

        # Otherwise, coast
        return 0
