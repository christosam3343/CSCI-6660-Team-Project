import math
import pygame
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH

from config import (
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    TRACK_PADDING,
    TRACK_SEED,
    FPS,
    ZOOM_MULTIPLIER,
    ROAD_VISUAL_SCALE,
    CAR_VISUAL_SCALE,
    AUTO_ZOOM,
    CAMERA_MARGIN,
    SIMULATION_FPS
)


class TrackRenderer:
    def __init__(self, env):
        self.env = env

        pygame.init()

        self.screen = pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT)
        )
        pygame.display.set_caption("Autonomous Track Racing")

        self.clock = pygame.time.Clock()
        self.title_font = pygame.font.SysFont("Arial", 28, bold=True)
        self.info_font = pygame.font.SysFont("Arial", 22)

        self.calculate_scale()

        # Remember the original camera zoom
        self.base_scale = self.scale

        self.create_background()

    def calculate_scale(self):
        """Fit the complete track inside the window with a closer zoom."""
        points = [
            point
            for polygon, color in self.env.unwrapped.road_poly
            for point in polygon
        ]

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]

        self.center_x = (min(xs) + max(xs)) / 2
        self.center_y = (min(ys) + max(ys)) / 2

        track_width = max(xs) - min(xs)
        track_height = max(ys) - min(ys)

        base_scale = min(
            (WINDOW_WIDTH - 2 * TRACK_PADDING) / track_width,
            (WINDOW_HEIGHT - 2 * TRACK_PADDING) / track_height
        )

        self.scale = base_scale * ZOOM_MULTIPLIER

    def world_to_screen(self, x, y):
        """Convert simulator coordinates to screen coordinates."""
        screen_x = (
            (x - self.center_x) * self.scale
            + WINDOW_WIDTH / 2
        )

        screen_y = (
            -(y - self.center_y) * self.scale
            + WINDOW_HEIGHT / 2
        )

        return int(screen_x), int(screen_y)

    def scale_polygon_world(self, polygon, scale_factor):
        """
        Visually enlarge a polygon around its centroid.
        This is visual only and does not affect the physics.
        """
        cx = sum(p[0] for p in polygon) / len(polygon)
        cy = sum(p[1] for p in polygon) / len(polygon)

        scaled = []
        for x, y in polygon:
            dx = x - cx
            dy = y - cy
            scaled.append((
                cx + dx * scale_factor,
                cy + dy * scale_factor
            ))

        return scaled

    def draw_start_line(self):
        """Draw a checkered start/finish line on the track."""
        _, beta, x, y = self.env.unwrapped.track[0]

        rows = 2
        columns = 10

        cell_width = (2 * TRACK_WIDTH) / columns
        cell_length = cell_width

        for row in range(rows):
            for col in range(columns):
                lateral = -TRACK_WIDTH + col * cell_width
                forward = (row - rows / 2) * cell_length

                corners = [
                    (lateral, forward),
                    (lateral + cell_width, forward),
                    (lateral + cell_width, forward + cell_length),
                    (lateral, forward + cell_length)
                ]

                points = []

                for u, v in corners:
                    world_x = (
                        x + u * math.cos(beta)
                        - v * math.sin(beta)
                    )
                    world_y = (
                        y + u * math.sin(beta)
                        + v * math.cos(beta)
                    )
                    points.append(
                        self.world_to_screen(world_x, world_y)
                    )

                color = (
                    (255, 255, 255)
                    if (row + col) % 2 == 0
                    else (0, 0, 0)
                )

                pygame.draw.polygon(self.background, color, points)

    def create_background(self):
        #Draw the stationary track without tile outlines.

        self.background = pygame.Surface(
            (WINDOW_WIDTH, WINDOW_HEIGHT)
        )

        self.background.fill((20, 135, 36))

        for polygon, color in self.env.unwrapped.road_poly:

            widened_polygon = self.scale_polygon_world(
                polygon, ROAD_VISUAL_SCALE
            )

            screen_points = [
                self.world_to_screen(x, y)
                for x, y in widened_polygon
            ]

            rgb = tuple(int(c) for c in color)

            pygame.draw.polygon(
                self.background,
                rgb,
                screen_points
            )

        self.draw_start_line()

    def draw_car(self):
        """Draw the car larger for visibility, without changing physics."""
        car = self.env.unwrapped.car
        hull_x, hull_y = car.hull.position

        for body in car.wheels + [car.hull]:
            color = (
                (220, 30, 30)
                if body is car.hull
                else (20, 20, 20)
            )

            for fixture in body.fixtures:
                world_points = []

                for vertex in fixture.shape.vertices:
                    world_point = body.GetWorldPoint(vertex)
                    world_points.append(
                        (world_point[0], world_point[1])
                    )

                # enlarge visually around car center
                scaled_points = []
                for x, y in world_points:
                    dx = x - hull_x
                    dy = y - hull_y
                    scaled_points.append((
                        hull_x + dx * CAR_VISUAL_SCALE,
                        hull_y + dy * CAR_VISUAL_SCALE
                    ))

                screen_points = [
                    self.world_to_screen(x, y)
                    for x, y in scaled_points
                ]

                pygame.draw.polygon(
                    self.screen,
                    color,
                    screen_points
                )

                # add subtle outline for readability
                pygame.draw.polygon(
                    self.screen,
                    (0, 0, 0),
                    screen_points,
                    1
                )

    def draw_telemetry(self, state, info, action_name):
        #Display live reinforcement learning statistics.

        if state is None or info is None:
            return

        panel_x = int(WINDOW_WIDTH * 0.27)
        panel_y = int(WINDOW_HEIGHT * 0.28)

        panel_width = 320
        panel_height = 280

        panel = pygame.Surface(
            (panel_width, panel_height),
            pygame.SRCALPHA
        )

        panel.fill((12, 35, 22, 230))

        self.screen.blit(
            panel,
            (panel_x, panel_y)
        )

        pygame.draw.rect(
            self.screen,
            (100, 150, 110),
            (panel_x, panel_y, panel_width, panel_height),
            width=1,
            border_radius=5
        )

        # Determine current episode status
        if info.get("valid_lap", False):
            status = "VALID LAP"
            status_color = (100, 255, 130)

        elif info.get("lap_finished", False):
            status = "INVALID LAP"
            status_color = (255, 170, 70)

        elif info.get("crashed", False):
            status = "TERMINAL FAILURE"
            status_color = (255, 100, 100)

        elif info.get("timed_out", False):
            status = "TIMEOUT"
            status_color = (255, 170, 70)

        elif info.get("off_track", False):
            status = "OFF TRACK"
            status_color = (255, 100, 100)

        else:
            status = "ON TRACK"
            status_color = (100, 255, 130)

        title_font = pygame.font.SysFont(
            "Arial", 21, bold=True
        )

        font = pygame.font.SysFont("Arial", 18)

        title = title_font.render(
            "LIVE RL TELEMETRY",
            True,
            (255, 255, 255)
        )

        self.screen.blit(
            title,
            (panel_x + 12, panel_y + 10)
        )

        rows = [
            ("Status", status),
            ("Action", action_name),
            ("Track coverage",
             f"{info.get('track_completion', 0):.1%}"),
            ("Total reward",
             f"{info.get('total_reward', 0):+.2f}"),
            ("Off-track events",
             str(info.get("off_track_events", 0))),
            ("Speed", f"{state[0]:.3f}"),
            ("Heading error", f"{state[1]:+.3f}"),
            ("Track offset", f"{state[2]:+.3f}"),
            ("Curvature", f"{state[3]:+.3f}"),
            ("Boundary proximity", f"{state[4]:.3f}")
        ]

        for index, (label, value) in enumerate(rows):

            y = panel_y + 42 + index * 22

            label_text = font.render(
                label,
                True,
                (200, 215, 205)
            )

            value_color = (
                status_color
                if index == 0
                else (255, 255, 255)
            )

            value_text = font.render(
                value,
                True,
                value_color
            )

            self.screen.blit(
                label_text,
                (panel_x + 12, y)
            )

            self.screen.blit(
                value_text,
                (
                    panel_x + panel_width
                    - value_text.get_width() - 12,
                    y
                )
            )

    def update_camera(self):
        #Keep the entire track and vehicle visible.

        if not AUTO_ZOOM:
            return

        car = self.env.unwrapped.car
        hull_x, hull_y = car.hull.position

        max_dx = 0.0
        max_dy = 0.0

        # Include the complete visually enlarged car
        for body in car.wheels + [car.hull]:

            for fixture in body.fixtures:

                for vertex in fixture.shape.vertices:

                    point = body.GetWorldPoint(vertex)

                    x = hull_x + (
                        point[0] - hull_x
                    ) * CAR_VISUAL_SCALE

                    y = hull_y + (
                        point[1] - hull_y
                    ) * CAR_VISUAL_SCALE

                    max_dx = max(
                        max_dx,
                        abs(x - self.center_x)
                    )

                    max_dy = max(
                        max_dy,
                        abs(y - self.center_y)
                    )

        available_width = (
            WINDOW_WIDTH / 2 - CAMERA_MARGIN
        )

        available_height = (
            WINDOW_HEIGHT / 2 - CAMERA_MARGIN
        )

        scale_x = available_width / max(max_dx, 0.001)
        scale_y = available_height / max(max_dy, 0.001)

        # Never zoom in beyond the original view
        target_scale = min(
            self.base_scale,
            scale_x,
            scale_y
        )

        # Rebuild the background when the zoom changes
        if abs(self.scale - target_scale) > 0.000001:

            self.scale = target_scale

            self.create_background()


    def render(
        self,
        steps=0,
        state=None,
        info=None,
        action_name="No action"
    ):
        """Display the full track, car and stats."""
        self.update_camera()

        self.screen.blit(self.background, (0, 0))

        velocity = self.env.unwrapped.car.hull.linearVelocity
        speed = math.hypot(velocity[0], velocity[1])

        title = self.title_font.render(
            "Autonomous Track Racing",
            True,
            (255, 255, 255)
        )

        stats = self.info_font.render(
            f"Track seed: {TRACK_SEED} | Time: {steps / SIMULATION_FPS:.2f}s",
            True,
            (255, 255, 255)
        )

        speed_text = self.info_font.render(
            f"Speed: {speed:.2f} units/s",
            True,
            (255, 255, 255)
        )

        controls = self.info_font.render(
            "Arrow keys: Drive | R: Reset | ESC: Exit",
            True,
            (255, 255, 255)
        )

        self.screen.blit(title, (16, 14))
        self.screen.blit(stats, (16, 54))
        self.screen.blit(speed_text, (16, 86))
        self.screen.blit(controls, (16, WINDOW_HEIGHT - 38))

        self.draw_telemetry(state, info, action_name)

        # Draw the car last so the telemetry cannot hide it
        self.draw_car()

        pygame.display.flip()
        self.clock.tick(FPS)

    def close(self):
        pygame.quit()