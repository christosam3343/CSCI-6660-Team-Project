"""Experimental Tabular Q-learning with driving alignment features."""

import argparse
import csv
import json
import math

from pathlib import Path

import numpy as np

from agents.q_learning import (
    QLearningAgent,
    discretize_state,
)

from config import ACTION_NAMES
from environment.racing_env import RacingEnv
from evaluate import evaluate
from train import get_epsilon

OUTPUT = Path("results/q_learning_alignment_v2")

TOTAL_STEPS = 100_000

CHECKPOINT_INTERVAL = 5_000

DENSE_CHECKPOINT_START = 80_000

DENSE_CHECKPOINT_INTERVAL = 250

ACTION_REPEAT = 3

TRAINING_SEED = 123

TRACK_SEED = 42


class AlignmentAgent(QLearningAgent):

    # Speed, alignment error, offset, curvature and movement
    bin_edges = (
        (0.05, 0.18, 0.28, 0.38),
        (-0.25, -0.08, 0.08, 0.25),
        (-0.55, 0.55),
        (-0.20, 0.20),
        (-0.002, 0.002),
    )

    bin_counts = tuple(len(edges) + 1 for edges in bin_edges)

    def __init__(self):

        super().__init__(
            learning_rate=0.15,
            discount_factor=0.99,
            seed=TRAINING_SEED,
            action_repeat=ACTION_REPEAT,
        )

    @staticmethod
    def transform_state(state, previous_state=None):

        state = np.asarray(state, dtype=np.float64)

        if state.shape != (5,):

            raise ValueError("Expected five observations")

        if not np.all(np.isfinite(state)):

            raise ValueError("Invalid observation")

        speed, heading, offset, curvature, _ = state

        movement = 0.0

        if previous_state is not None:

            movement = offset - float(previous_state[2])

        # Combine heading, road direction and lateral position
        alignment = (
            -math.pi * heading + 0.40 * offset + 0.35 * curvature + 2.0 * movement
        )

        return np.array(
            [
                speed,
                np.clip(alignment, -1.0, 1.0),
                offset,
                curvature,
                movement,
            ],
            dtype=np.float64,
        )


def training_adjustment(state, next_state, stationary_steps):
    """Additional training feedback using observed vehicle behavior."""

    speed = float(next_state[0])

    alignment = abs(float(next_state[1]))

    previous_alignment = abs(float(state[1]))

    offset = abs(float(next_state[2]))

    curvature = abs(float(next_state[3]))

    # Encourage lower speeds on sharper bends
    target_speed = 0.30 - 0.12 * curvature

    speed_error = abs(speed - target_speed)

    # Reward improvements in driving alignment
    alignment_improvement = previous_alignment - alignment

    adjustment = (
        0.20 * alignment_improvement
        - 0.025 * alignment
        - 0.010 * offset
        - 0.040 * speed_error
    )

    # Discourage prolonged stationary behavior
    if stationary_steps >= 25:

        adjustment -= 0.025

    # Discourage excessive corner entry speed
    if curvature > 0.20 and speed > 0.35:

        adjustment -= 0.03

    return float(adjustment)


def evaluate_checkpoint(agent, step):
    """Evaluate a frozen copy without training adjustments."""

    frozen = AlignmentAgent()

    frozen.q_table = agent.q_table.copy()

    original = frozen.q_table.copy()

    result = evaluate(
        frozen,
        episodes=1,
        track_seed=TRACK_SEED,
        max_episode_steps=3000,
        action_repeat=ACTION_REPEAT,
    )[0]

    assert np.array_equal(original, frozen.q_table)

    row = {
        "training_steps": step,
        "coverage": float(result["track_completion"]),
        "reward": float(result["total_reward"]),
        "off_track_events": int(result["off_track_events"]),
        "crashed": bool(result["crashed"]),
        "timed_out": bool(result["timed_out"]),
        "valid_lap": bool(result["valid_lap"]),
        "episode_steps": int(result["episode_steps"]),
    }

    print(
        f"\nCHECKPOINT {step:,} | "
        f"Coverage: {row['coverage']:.2%} | "
        f"Reward: {row['reward']:+.2f} | "
        f"Crash: {row['crashed']} | "
        f"Valid lap: {row['valid_lap']}\n"
    )

    return row


def save_csv(path, rows):

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=rows[0].keys())

        writer.writeheader()

        writer.writerows(rows)


def train_alignment(output_dir=OUTPUT):

    if output_dir.exists():

        raise FileExistsError(f"{output_dir} already exists. Previous results protected.")

    output_dir.mkdir(parents=True)

    agent = AlignmentAgent()

    env = RacingEnv(
        track_seed=TRACK_SEED,
        max_episode_steps=3000,
    )

    training_rows = []

    checkpoints = []

    best_score = None

    best_training_score = None

    best_recording = None

    global_step = 0

    episode = 0

    next_checkpoint = CHECKPOINT_INTERVAL

    configuration = {
        "algorithm": "Tabular Q-learning",
        "experiment": "Alignment V2",
        "training_steps": TOTAL_STEPS,
        "track_seed": TRACK_SEED,
        "training_seed": TRAINING_SEED,
        "learning_rate": agent.learning_rate,
        "discount_factor": agent.discount_factor,
        "action_repeat": ACTION_REPEAT,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "dense_checkpoint_start": DENSE_CHECKPOINT_START,
        "dense_checkpoint_interval": DENSE_CHECKPOINT_INTERVAL,
        "training_adjustment": True,
        "evaluation_epsilon": 0.0,
        "q_table_shape": list(agent.q_table.shape),
        "bin_edges": agent.bin_edges,
    }

    with (output_dir / "config.json").open("w", encoding="utf-8") as file:

        json.dump(configuration, file, indent=4)

    try:

        while global_step < TOTAL_STEPS:

            episode += 1

            raw_state, info = env.reset()

            state = agent.transform_state(raw_state)

            terminated = False

            truncated = False

            stationary_steps = 0

            training_reward = 0.0

            actions = []

            episode_start = global_step

            while not terminated and not truncated and global_step < TOTAL_STEPS:

                epsilon = get_epsilon(global_step, TOTAL_STEPS)

                action = agent.select_action(state, epsilon)

                decision_state = state.copy()

                rewards = []

                for _ in range(ACTION_REPEAT):

                    if global_step >= TOTAL_STEPS:

                        break

                    (
                        next_raw_state,
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = env.step(action)

                    next_state = agent.transform_state(next_raw_state, raw_state)

                    if next_state[0] < 0.005:

                        stationary_steps += 1

                    else:

                        stationary_steps = 0

                    adjustment = training_adjustment(
                        state, next_state, stationary_steps
                    )

                    adjusted_reward = reward + adjustment

                    rewards.append(adjusted_reward)

                    training_reward += adjusted_reward

                    actions.append(int(action))

                    global_step += 1

                    raw_state = next_raw_state

                    state = next_state

                    if terminated or truncated:

                        break

                agent.update_block(decision_state, action, rewards, state, terminated)

                if global_step >= next_checkpoint or global_step == TOTAL_STEPS:

                    result = evaluate_checkpoint(agent, global_step)

                    checkpoints.append(result)

                    score = (
                        result["valid_lap"],
                        result["coverage"],
                        result["reward"],
                    )

                    if best_score is None or score > best_score:

                        best_score = score

                        agent.save(output_dir / "best_model.npz")

                        print("New best frozen model:", f"{result['coverage']:.2%}")

                    if next_checkpoint >= DENSE_CHECKPOINT_START:

                        next_checkpoint += DENSE_CHECKPOINT_INTERVAL

                    else:

                        next_checkpoint += CHECKPOINT_INTERVAL

                    save_csv(output_dir / "checkpoint_evaluation.csv", checkpoints)

            row = {
                "episode": episode,
                "global_step": global_step,
                "episode_steps": len(actions),
                "epsilon": float(epsilon),
                "coverage": float(info["track_completion"]),
                "reward": float(info["total_reward"]),
                "training_reward": float(training_reward),
                "off_track_events": int(info["off_track_events"]),
                "crashed": bool(info["crashed"]),
                "timed_out": bool(info["timed_out"]),
                "valid_lap": bool(info["valid_lap"]),
                "episode_complete": bool(terminated or truncated),
            }

            training_rows.append(row)

            print(
                f"Episode {episode:4d} | "
                f"Steps: {global_step:,}/{TOTAL_STEPS:,} | "
                f"Coverage: {row['coverage']:.2%} | "
                f"Reward: {row['reward']:+.2f} | "
                f"Epsilon: {epsilon:.3f}"
            )

            training_score = (
                row["valid_lap"],
                row["coverage"],
                row["reward"],
            )

            if row["episode_complete"] and (
                best_training_score is None or training_score > best_training_score
            ):

                best_training_score = training_score

                best_recording = {
                    **row,
                    "track_seed": TRACK_SEED,
                    "start_interaction": episode_start,
                    "actions": actions,
                }

                with (output_dir / "best_training_replay.json").open(
                    "w", encoding="utf-8"
                ) as file:

                    json.dump(best_recording, file)

        agent.save(output_dir / "final_model.npz")

        save_csv(output_dir / "training.csv", training_rows)

    finally:

        env.close()

    best = max(
        checkpoints,
        key=lambda row: (
            row["valid_lap"],
            row["coverage"],
            row["reward"],
        ),
    )

    print("\n===== ALIGNMENT PILOT RESULTS =====")

    print("Training interactions:", global_step)

    print("Episodes:", episode)

    print("Best frozen checkpoint:", best["training_steps"])

    print("Best frozen coverage:", f"{best['coverage']:.2%}")

    print("Best frozen reward:", best["reward"])

    print("Valid lap:", best["valid_lap"])

    print("Best training coverage:", f"{best_recording['coverage']:.2%}")

    print("Saved results:", output_dir)


def check():

    agent = AlignmentAgent()

    print("Q-table shape:", agent.q_table.shape)

    print("Allocated Q-values:", agent.q_table.size)

    assert agent.q_table.size == 3375

    original = np.array([0.25, 0.0, 0.0, 0.0, 0.0])

    left_corner = np.array([0.25, 0.0, 0.0, 0.8, 0.0])

    right_corner = np.array([0.25, 0.0, 0.0, -0.8, 0.0])

    straight = agent.transform_state(original)

    left = agent.transform_state(left_corner)

    right = agent.transform_state(right_corner)

    assert left[1] > 0

    assert right[1] < 0

    assert straight[1] == 0

    assert np.isfinite(left).all()

    assert np.isfinite(right).all()

    assert np.all(agent.q_table == 0)

    stationary = np.zeros(5)

    assert training_adjustment(stationary, stationary, 50) < training_adjustment(
        stationary, stationary, 0
    )

    agent.update_block(straight, 3, [0.1, 0.1, 0.1], left, False)

    assert np.count_nonzero(agent.q_table) == 1

    print("All alignment checks passed.")


def main():

    parser = argparse.ArgumentParser(
        description="Tabular Q-learning alignment experiment"
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument("--check", action="store_true")

    mode.add_argument("--train", action="store_true")

    parser.add_argument("--output-dir", type=Path, default=OUTPUT,
                        help="New directory for training results")
    args = parser.parse_args()

    if args.check:

        check()

    elif args.train:

        check()

        train_alignment(args.output_dir)


if __name__ == "__main__":

    main()
