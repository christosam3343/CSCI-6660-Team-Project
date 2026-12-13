import argparse
from email import parser
import json
import platform
import re
import subprocess
import time

from pathlib import Path
from importlib.metadata import version
from agents.structured_exploration import StructuredExploration
from dataclasses import asdict
from reward_shaping import RewardShapingConfig

import numpy as np

from agents.q_learning import (
    QLearningAgent,
    CompactQLearningAgent,
    DynamicsQLearningAgent,
    DYNAMICS_OFFSET_THRESHOLD,
)

from config import (
    TRAINING_STEPS,
    TRAINING_SEED,
    TRACK_SEED,
    LEARNING_RATE,
    DISCOUNT_FACTOR,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY_FRACTION,
    MAX_EPISODE_STEPS,
)

from train import train


def main():
    """Train and save a Tabular Q-Learning agent."""

    parser = argparse.ArgumentParser(description="Train the Tabular Q-Learning agent")

    parser.add_argument("--steps", type=int, default=TRAINING_STEPS)

    parser.add_argument("--seed", type=int, default=TRAINING_SEED)

    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)

    parser.add_argument("--discount-factor", type=float, default=DISCOUNT_FACTOR)

    parser.add_argument(
        "--discretization",
        choices=["original", "compact", "dynamics"],
        default="original",
        help="State representation used by the Q-Learning agent",
    )

    parser.add_argument("--name", type=str, default="q_learning_final")

    parser.add_argument(
        "--exploration-block",
        type=int,
        default=1,
        help="Number of steps to sustain an exploratory action",
    )

    parser.add_argument(
        "--action-repeat",
        type=int,
        default=1,
        help="Number of physics steps per policy decision",
    )

    parser.add_argument(
        "--reward-shaping",
        action="store_true",
        help="Enable shared training-only reward shaping",
    )

    args = parser.parse_args()

    # Validate training parameters
    if args.steps <= 0:
        parser.error("Training steps must be positive")

    if args.seed < 0:
        parser.error("Seed must be non-negative")

    if not 0 < args.learning_rate <= 1:
        parser.error("Learning rate must be between 0 and 1")

    if not 0 <= args.discount_factor < 1:
        parser.error("Discount factor must be in [0, 1)")

    if args.exploration_block < 1:
        parser.error("Exploration block must be positive")

    if args.action_repeat < 1:
        parser.error("Action repeat must be positive")

    # Avoid combining two different action persistence mechanisms
    if args.action_repeat > 1 and args.exploration_block > 1:

        parser.error("Cannot combine action repetition with " "structured exploration")

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Invalid experiment name")

    # Configure experiment output paths
    model_path = Path(f"models/{args.name}.npz")

    results_path = Path(f"results/{args.name}_training.csv")

    config_path = Path(f"results/{args.name}_config.json")

    # Prevent accidental overwriting
    for filepath in (model_path, results_path, config_path):
        if filepath.exists():
            parser.error(
                f"Output already exists: {filepath}. "
                "Choose a different experiment name."
            )

    # Select the requested state representation
    agent_classes = {
        "original": QLearningAgent,
        "compact": CompactQLearningAgent,
        "dynamics": DynamicsQLearningAgent,
    }

    agent_class = agent_classes[args.discretization]

    # Initialize a fresh Q-Learning agent
    agent = agent_class(
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        seed=args.seed,
        action_repeat=args.action_repeat,
    )
    # Configure the training exploration strategy
    if args.exploration_block > 1:

        training_agent = StructuredExploration(
            agent,
            block_steps=args.exploration_block,
            max_episode_steps=MAX_EPISODE_STEPS,
        )

    else:
        training_agent = agent

    print("\n" + "=" * 55)
    print("TABULAR Q-LEARNING TRAINING")
    print("=" * 55)

    print("Experiment:", args.name)
    print("Training steps:", args.steps)
    print("Track seed:", TRACK_SEED)
    print("Agent seed:", args.seed)
    print("Learning rate:", args.learning_rate)
    print("Discount factor:", args.discount_factor)
    print("Discretization:", args.discretization)
    print("Agent class:", agent.__class__.__name__)

    if args.discretization == "dynamics":

        print("Fifth feature: Signed track-offset change")
        print("Movement threshold:", DYNAMICS_OFFSET_THRESHOLD)
        print("Movement interval: One physics step")

    else:

        print("Fifth feature: Boundary proximity")

    print("Exploration block:", args.exploration_block)
    print("Action repeat:", args.action_repeat)
    print("Reward shaping:", args.reward_shaping)
    print("Q-table shape:", agent.q_table.shape)
    print("Total Q-values:", agent.q_table.size)

    print("=" * 55 + "\n")

    # Record the source revision
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()

    git_dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )

    # Begin training
    start_time = time.perf_counter()

    results = train(
        training_agent,
        total_steps=args.steps,
        max_episode_steps=MAX_EPISODE_STEPS,
        results_path=results_path,
        reward_shaping=args.reward_shaping,
        action_repeat=args.action_repeat,
    )

    training_duration = time.perf_counter() - start_time

    # Verify the training step budget
    if results[-1]["global_step"] != args.steps:
        raise RuntimeError("Training step budget was not reached")

    # Verify that learned values remain finite
    if not np.all(np.isfinite(agent.q_table)):
        raise RuntimeError("Q-table contains non-finite values")

    # Save the trained model
    agent.save(model_path)

    # Q-table learning diagnostics
    nonzero_q_values = int(np.count_nonzero(agent.q_table))

    changed_percentage = (nonzero_q_values / agent.q_table.size) * 100

    # Record the experimental configuration
    metadata = {
        "algorithm": "Tabular Q-Learning",
        "experiment_name": args.name,
        "training_steps": args.steps,
        "track_seed": TRACK_SEED,
        "training_seed": args.seed,
        "learning_rate": args.learning_rate,
        "discount_factor": args.discount_factor,
        "epsilon_start": EPSILON_START,
        "epsilon_end": EPSILON_END,
        "epsilon_decay_fraction": EPSILON_DECAY_FRACTION,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "discretization": args.discretization,
        "agent_class": agent.__class__.__name__,
        "state_features": [
            "speed",
            "heading_error",
            "track_offset",
            "upcoming_curvature",
            (
                "signed_offset_change"
                if args.discretization == "dynamics"
                else "boundary_proximity"
            ),
        ],
        "dynamics_enabled": args.discretization == "dynamics",
        "dynamics_config": (
            {
                "representation_version": 1,
                "movement_threshold": DYNAMICS_OFFSET_THRESHOLD,
                "movement_interval_physics_steps": 1,
                "initial_offset_change": 0.0,
                "movement_formula": ("current_track_offset - previous_track_offset"),
            }
            if args.discretization == "dynamics"
            else None
        ),
        "state_bin_edges": agent.bin_edges,
        "state_bin_counts": agent.bin_counts,
        "q_table_shape": agent.q_table.shape,
        "total_q_values": int(agent.q_table.size),
        "nonzero_q_values": nonzero_q_values,
        "training_duration_seconds": training_duration,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "gymnasium_version": version("gymnasium"),
        "pygame_version": version("pygame"),
        "model_path": str(model_path),
        "results_path": str(results_path),
        "exploration_block": args.exploration_block,
        "action_repeat": args.action_repeat,
        "temporal_abstraction": args.action_repeat > 1,
        "policy_decisions": sum(
            (row["episode_steps"] + args.action_repeat - 1) // args.action_repeat
            for row in results
        ),
        "reward_shaping": args.reward_shaping,
        "reward_shaping_config": (
            asdict(RewardShapingConfig()) if args.reward_shaping else None
        ),
    }

    config_path.parent.mkdir(parents=True, exist_ok=True)

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 55)
    print("TRAINING COMPLETE")
    print("=" * 55)

    print("Total steps:", args.steps)
    print("Episode records:", len(results))

    print(f"Training duration: " f"{training_duration:.2f} seconds")

    print(f"Training speed: " f"{args.steps / training_duration:.2f} steps/s")

    print("Total Q-values:", agent.q_table.size)
    print("Nonzero Q-values:", nonzero_q_values)

    print(f"Nonzero Q-value percentage: " f"{changed_percentage:.2f}%")

    print(f"Minimum Q-value: {agent.q_table.min():.6f}")
    print(f"Maximum Q-value: {agent.q_table.max():.6f}")

    print("Model saved to:", model_path)
    print("Statistics saved to:", results_path)
    print("Configuration saved to:", config_path)

    print("=" * 55)


if __name__ == "__main__":
    main()
