import argparse
import time

from statistics import mean

import numpy as np

from config import TRACK_SEED

from config import (
    EVALUATION_EPISODES,
    EVALUATION_SEED,
    EVALUATION_EPSILON,
    MAX_EPISODE_STEPS,
)

from environment.racing_env import RacingEnv

from train import RandomTestAgent, save_results


def evaluate(
    agent,
    episodes=EVALUATION_EPISODES,
    max_episode_steps=MAX_EPISODE_STEPS,
    results_path=None,
    track_seed=TRACK_SEED,
    action_repeat=None,
):
    """Evaluate an agent without updating its parameters."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")

    # Obtain the decision interval associated with the agent
    configured_repeat = getattr(agent, "action_repeat", None)

    # Automatically restore the trained decision interval
    if action_repeat is None:

        action_repeat = configured_repeat if configured_repeat is not None else 1

    # Validate the action repetition interval
    if (
        isinstance(action_repeat, bool)
        or not isinstance(action_repeat, (int, np.integer))
        or action_repeat < 1
    ):
        raise ValueError("action_repeat must be a positive integer")

    action_repeat = int(action_repeat)

    # Reject incompatible evaluation configurations
    if configured_repeat is not None and configured_repeat != action_repeat:

        raise ValueError(
            "Evaluation action_repeat does not match "
            "the agent's trained action_repeat"
        )

    # Optional agent-specific observation transformation
    transform_state = getattr(agent, "transform_state", None)

    if transform_state is not None and not callable(transform_state):

        raise TypeError("Agent transform_state must be callable")

    env = RacingEnv(max_episode_steps=max_episode_steps, track_seed=track_seed)

    results = []

    try:
        bind = getattr(agent, "bind_environment", None)

        if callable(bind):
            bind(env)

        for episode in range(1, episodes + 1):

            episode_start = time.perf_counter()

            # Preserve the original environment observation
            raw_state, info = env.reset()

            # Initialize agent-specific features at episode reset
            if transform_state is not None:

                state = transform_state(raw_state)

            else:

                state = raw_state

            terminated = False
            truncated = False

            while not terminated and not truncated:

                # Select one action without exploration
                # The random baseline remains random
                action = agent.select_action(state, EVALUATION_EPSILON)

                # Execute the selected action for the
                # configured decision interval
                for _ in range(action_repeat):

                    (
                        next_raw_state,
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = env.step(action)

                    # Transform consecutive raw physics observations
                    if transform_state is not None:

                        state = transform_state(next_raw_state, raw_state)

                    else:

                        state = next_raw_state

                    # Preserve raw history for the next physics step
                    raw_state = next_raw_state

                    # Stop immediately at an episode boundary
                    if terminated or truncated:
                        break

                # Evaluation never updates learned parameters

            execution_time = time.perf_counter() - episode_start
            result = {
                "episode": episode,
                "track_seed": info["track_seed"],
                "episode_steps": info["steps"],
                "action_repeat": action_repeat,
                "policy_decisions": (info["steps"] + action_repeat - 1)
                // action_repeat,
                "elapsed_time": info["elapsed_time"],
                "execution_time_seconds": execution_time,
                "total_reward": info["total_reward"],
                "track_completion": info["track_completion"],
                "lap_finished": info["lap_finished"],
                "valid_lap": info["valid_lap"],
                "lap_time": info["lap_time"],
                "off_track_events": info["off_track_events"],
                "off_track_steps": info["off_track_steps"],
                "crashed": info["crashed"],
                "timed_out": info["timed_out"],
            }

            results.append(result)

            print(
                f"Episode {episode:3d}/{episodes} | "
                f"Sim Time: {info['elapsed_time']:.2f}s | "
                f"Exec Time: {execution_time:.2f}s | "
                f"Reward: {info['total_reward']:+.2f} | "
                f"Coverage: {info['track_completion']:.1%} | "
                f"Valid lap: {info['valid_lap']} | "
                f"Off-track events: {info['off_track_events']}"
            )

    finally:
        env.close()

    if results_path is not None:
        save_results(results, results_path)

    return results


def summarize_results(results, agent_name):
    """Calculate aggregate evaluation statistics."""

    if not results:
        raise ValueError("No evaluation results")

    total_episodes = len(results)

    valid_lap_times = [
        row["lap_time"]
        for row in results
        if row["valid_lap"] and row["lap_time"] is not None
    ]

    completed_laps = sum(row["lap_finished"] for row in results)

    valid_laps = len(valid_lap_times)

    off_track_episodes = sum(row["off_track_events"] > 0 for row in results)

    crashes = sum(row["crashed"] for row in results)

    timeouts = sum(row["timed_out"] for row in results)

    return {
        "agent": agent_name,
        "episodes": total_episodes,
        "completed_laps": completed_laps,
        "valid_laps": valid_laps,
        "valid_lap_rate": valid_laps / total_episodes,
        "mean_valid_lap_time": (mean(valid_lap_times) if valid_lap_times else None),
        "best_valid_lap_time": (min(valid_lap_times) if valid_lap_times else None),
        "off_track_rate": (off_track_episodes / total_episodes),
        "crash_rate": crashes / total_episodes,
        "timeout_rate": timeouts / total_episodes,
        "mean_off_track_events": mean(row["off_track_events"] for row in results),
        "mean_track_completion": mean(row["track_completion"] for row in results),
        "mean_reward": mean(row["total_reward"] for row in results),
        "mean_simulation_time_seconds": mean(
            row.get("elapsed_time", 0.0) for row in results
        ),
        "mean_execution_time_seconds": mean(
            row.get("execution_time_seconds", 0.0) for row in results
        ),
        "total_execution_time_seconds": sum(
            row.get("execution_time_seconds", 0.0) for row in results
        ),
    }


def print_summary(summary):
    """Display evaluation results in the terminal."""

    print("\n" + "=" * 55)
    print("EVALUATION SUMMARY")
    print("=" * 55)

    for key, value in summary.items():

        label = key.replace("_", " ").title()

        if value is None:
            value = "N/A"

        elif key.endswith("_rate"):
            value = f"{value:.2%}"

        elif key == "mean_track_completion":
            value = f"{value:.2%}"

        elif isinstance(value, float):
            value = f"{value:.2f}"

        print(f"{label:28s}: {value}")

    print("=" * 55)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--random", action="store_true")

    parser.add_argument("--episodes", type=int, default=EVALUATION_EPISODES)

    args = parser.parse_args()

    if not args.random:
        parser.error("Use --random until the learning " "agents are implemented.")

    agent = RandomTestAgent(seed=EVALUATION_SEED)

    results = evaluate(
        agent, episodes=args.episodes, results_path="results/random_evaluation.csv"
    )

    summary = summarize_results(results, "Random baseline")

    save_results([summary], "results/random_summary.csv")

    print_summary(summary)
