import math
import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import argparse
import pygame

from config import ACTION_NAMES, TRACK_SEED
from environment.racing_env import RacingEnv
from environment.renderer import TrackRenderer
from agents.waypoint_baseline import WaypointBaseline
from agents.q_learning import QLearningAgent
from pathlib import Path


def main():

    parser = argparse.ArgumentParser(description="Autonomous Racing Demonstration")

    parser.add_argument(
        "--agent", choices=["manual", "waypoint", "q_learning"], default="manual"
    )

    parser.add_argument("--seed", type=int, default=TRACK_SEED)

    parser.add_argument(
        "--model", type=str, default=None, help="Path to a trained Q-Learning model"
    )

    args = parser.parse_args()

    agent = None

    # Load the trained Q-Learning model
    if args.agent == "q_learning":

        if args.model is None:
            parser.error("Q-Learning requires --model")

        if not Path(args.model).is_file():
            parser.error(f"Model file not found: {args.model}")

        agent = QLearningAgent()
        agent.load(args.model)

        print("Loaded Q-Learning model:", args.model)

    # Initialize the racing environment
    env = RacingEnv(track_seed=args.seed)

    # Initialize the waypoint controller
    if args.agent == "waypoint":

        agent = WaypointBaseline()
        agent.bind_environment(env)

    renderer = None

    try:
        state, info = env.reset()

        renderer = TrackRenderer(env)
        pygame.display.set_caption(
            f"Autonomous Track Racing | "
            f"{args.agent.upper()} | "
            f"Track {args.seed}"
        )

        running = True
        episode_finished = False
        action = 0
        action_name = "No action"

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

                if agent is not None:

                    # Restore the agent's decision interval
                    action_repeat = getattr(agent, "action_repeat", 1)

                    # Select a new action at decision boundaries
                    if info["steps"] % action_repeat == 0:

                        action = agent.select_action(state, epsilon=0.0)

                else:

                    # Manual driving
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

                        # Speed before executing the action
                velocity = env.unwrapped.car.hull.linearVelocity
                previous_speed = math.hypot(velocity[0], velocity[1])

                # Execute action
                state, reward, terminated, truncated, info = env.step(action)

                # Speed after executing the action
                velocity = env.unwrapped.car.hull.linearVelocity
                current_speed = math.hypot(velocity[0], velocity[1])

                speed_change = current_speed - previous_speed

                # Default action label
                action_name = ACTION_NAMES[action]

                # Improve displayed action
                if action == 4:
                    action_name = "Brake"

                elif action == 0 and speed_change < -0.01:
                    action_name = "Decelerate"

                elif action == 1 and speed_change < -0.01:
                    action_name = "Steer right / Decel"

                elif action == 2 and speed_change < -0.01:
                    action_name = "Steer left / Decel"

                elif action == 3 and speed_change < -0.01:
                    action_name = "Throttle / Decel"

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
                action_name=action_name,
            )

    finally:
        env.close()

        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    main()
