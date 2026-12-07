import pygame

from config import ACTION_NAMES
from environment.racing_env import RacingEnv
from environment.renderer import TrackRenderer


def main():

    env = RacingEnv()
    renderer = None

    try:
        state, info = env.reset()

        renderer = TrackRenderer(env)

        running = True
        episode_finished = False
        action = 0

        while running:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_r:
                        state, info = env.reset()
                        episode_finished = False
                        action = 0

            if not running:
                break

            if not episode_finished:

                keys = pygame.key.get_pressed()

                action = 0

                if keys[pygame.K_DOWN]:
                    action = 4

                elif keys[pygame.K_LEFT]:
                    action = 2

                elif keys[pygame.K_RIGHT]:
                    action = 1

                elif keys[pygame.K_UP]:
                    action = 3

                state, reward, terminated, truncated, info = (
                    env.step(action)
                )

                episode_finished = terminated or truncated

                if episode_finished:

                    print("\nEpisode completed")
                    print("Valid lap:", info["valid_lap"])
                    print("Lap time:", info["lap_time"])
                    print("Off-track events:", info["off_track_events"])
                    print("Total reward:", info["total_reward"])
                    print("Track coverage:", info["track_completion"])
                    print("Terminal failure:", info["crashed"])
                    print("Timed out:", info["timed_out"])

            renderer.render(
                steps=info.get("steps", 0),
                state=state,
                info=info,
                action_name=ACTION_NAMES[action]
            )

    finally:
        env.close()

        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    main()
