from environment.racing_env import RacingEnv
from reward_shaping import RewardShaper

import csv
import argparse
import time
from pathlib import Path

import numpy as np

from config import (
    TRAINING_STEPS,
    TRAINING_SEED,
    TRACK_SEED,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY_FRACTION,
    MAX_EPISODE_STEPS,
    NUM_ACTIONS,
)

from environment.racing_env import RacingEnv


def get_epsilon(step, total_steps):
    """Calculate exploration probability."""

    decay_steps = max(1, int(total_steps * EPSILON_DECAY_FRACTION))

    progress = min(step / decay_steps, 1.0)

    return EPSILON_START + (EPSILON_END - EPSILON_START) * progress


def save_results(results, filepath):
    """Save episode statistics to a CSV file."""

    filepath = Path(filepath)

    filepath.parent.mkdir(parents=True, exist_ok=True)

    with filepath.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=results[0].keys())

        writer.writeheader()
        writer.writerows(results)


def train(
    agent,
    total_steps=TRAINING_STEPS,
    max_episode_steps=MAX_EPISODE_STEPS,
    results_path=None,
    reward_shaping=False,
    action_repeat=1,
):
    """Shared training loop for either learning agent."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")

    # Validate the action repetition interval
    if (
        isinstance(action_repeat, bool)
        or not isinstance(action_repeat, (int, np.integer))
        or action_repeat < 1
    ):
        raise ValueError("action_repeat must be a positive integer")

    action_repeat = int(action_repeat)

    # Repeated actions require duration-aware learning
    if action_repeat > 1 and not callable(getattr(agent, "update_block", None)):

        raise ValueError("Action repetition requires an agent with update_block()")

    # Verify agreement with the agent's decision interval
    configured_repeat = getattr(agent, "action_repeat", None)

    if configured_repeat is not None and configured_repeat != action_repeat:

        raise ValueError("Agent action_repeat does not match training action_repeat")

    # Optional agent-specific observation transformation
    transform_state = getattr(agent, "transform_state", None)

    if transform_state is not None and not callable(transform_state):

        raise TypeError("Agent transform_state must be callable")

    env = RacingEnv(track_seed=TRACK_SEED, max_episode_steps=max_episode_steps)

    shaper = RewardShaper() if reward_shaping else None

    results = []
    global_step = 0
    episode = 0

    start_time = time.perf_counter()

    try:

        while global_step < total_steps:

            episode += 1

            # Preserve the original environment observation
            raw_state, info = env.reset()

            # Initialize agent-specific features at episode reset
            if transform_state is not None:

                state = transform_state(raw_state)

            else:

                state = raw_state

            if shaper is not None:
                shaper.reset()

            training_total_reward = 0.0
            shaping_total = 0.0

            terminated = False
            truncated = False

            while not terminated and not truncated and global_step < total_steps:

                # Exploration remains based on environment interactions
                epsilon = get_epsilon(global_step, total_steps)

                # Select one action for the decision interval
                action = agent.select_action(state, epsilon)

                # Store rewards from the executed physics steps
                block_rewards = []

                # Never exceed the remaining interaction budget
                block_steps = min(action_repeat, total_steps - global_step)

                for _ in range(block_steps):

                    # Execute one physics step
                    (
                        next_raw_state,
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = env.step(action)

                    # Transform consecutive raw physics observations
                    if transform_state is not None:

                        next_state = transform_state(next_raw_state, raw_state)

                    else:

                        next_state = next_raw_state

                    # Preserve raw history for the next physics step
                    raw_state = next_raw_state

                    # Reward shaping always uses original features
                    shaping_adjustment = 0.0

                    if shaper is not None:

                        shaping_adjustment = shaper.adjustment(next_raw_state)

                    training_reward = reward + shaping_adjustment

                    # Preserve every individual reward
                    block_rewards.append(training_reward)

                    # Record undiscounted episode statistics
                    training_total_reward += training_reward
                    shaping_total += shaping_adjustment

                    # Count every environment interaction
                    global_step += 1

                    # Stop immediately at the episode boundary
                    if terminated or truncated:
                        break

                # Standard one-step learning
                if action_repeat == 1:

                    agent.update(
                        state, action, block_rewards[0], next_state, terminated
                    )

                # Duration-aware Q-Learning
                else:

                    agent.update_block(
                        state, action, block_rewards, next_state, terminated
                    )

                # Advance to the next decision state
                state = next_state

            # Record episode statistics
            result = {
                "episode": episode,
                "global_step": global_step,
                "episode_steps": info["steps"],
                "epsilon": epsilon,
                "total_reward": info["total_reward"],
                "training_total_reward": training_total_reward,
                "shaping_total": shaping_total,
                "reward_shaping": reward_shaping,
                "track_completion": info["track_completion"],
                "valid_lap": info["valid_lap"],
                "lap_time": info["lap_time"],
                "off_track_events": info["off_track_events"],
                "off_track_steps": info["off_track_steps"],
                "crashed": info["crashed"],
                "timed_out": info["timed_out"],
                "episode_complete": bool(terminated or truncated),
                "training_time_seconds": (time.perf_counter() - start_time),
            }

            results.append(result)

            print(
                f"Episode {episode:4d} | "
                f"Steps: {global_step}/{total_steps} | "
                f"Reward: {info['total_reward']:+.2f} | "
                f"Training reward: {training_total_reward:+.2f} | "
                f"Coverage: {info['track_completion']:.1%} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Valid lap: {info['valid_lap']}"
            )

    finally:
        env.close()

    if results_path is not None:
        save_results(results, results_path)

    return results


class RandomTestAgent:
    """Temporary random agent for testing the training loop."""

    def __init__(self, seed=TRAINING_SEED):
        self.rng = np.random.default_rng(seed)

    def select_action(self, state, epsilon=0.0):
        return int(self.rng.integers(NUM_ACTIONS))

    def update(self, state, action, reward, next_state, terminated):
        # No learning in the random test agent.
        pass


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # approximate-q-learning agent
    parser.add_argument("--agent", choices=["random", "approximate"], default="random")

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--model-path", default=None)

    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    parser.add_argument("--results-path", default=None)
    args = parser.parse_args()

    # determine training steps
    if args.steps is not None:
        training_steps = args.steps
    elif args.smoke_test:
        training_steps = 1000
    else:
        training_steps = TRAINING_STEPS

    # Random baseline (smoke test)
    if args.agent == "random":
        if not args.smoke_test:
            parser.error("The random agent is only for smoke testing.")

        agent = RandomTestAgent()

        train(agent, total_steps=training_steps, results_path="results/random_smoke_test.csv")
    else:
        from agents.approximate_q_learning import ApproximateQLearningAgent
        agent = ApproximateQLearningAgent(seed=args.seed, learning_rate=args.learning_rate)

        if args.smoke_test:
            training_results_path = "results/approximate_q_learning_smoke.csv"
            saved_model_path = Path(args.model_path or
                                    "models/approximate_q_learning_smoke.npy")
        else:
            training_results_path = "results/approximate_q_learning_training.csv"
            saved_model_path = Path(args.model_path or "models/approximate_q_learning_seed42.npy")

        training_results_path = args.results_path or training_results_path
        train(agent, total_steps=training_steps, results_path=training_results_path)

        # create model directory if does not exist
        saved_model_path.parent.mkdir(parents=True, exist_ok=True)

        # save learned weights to file
        agent.save(saved_model_path)

        print(f"\nModel saved to: {saved_model_path}")