"""Compact tabular Q-learning with a training-only braking penalty."""

import csv
import json
import subprocess
import time

from pathlib import Path

import numpy as np

from agents.q_learning import CompactQLearningAgent
from config import TRACK_SEED
from evaluate import evaluate
from train import train, save_results

TOTAL_STEPS = 100000
TRAINING_SEED = 123

BRAKING_PENALTY = 0.02

MIN_SPEED = 0.005
MAX_SPEED = 0.25
MAX_HEADING = 0.025
MAX_OFFSET = 0.20
MAX_CURVATURE = 0.05

OUTPUT = Path("results/compact_braking_v1")

BASELINE = Path("results/compact_checkpoint_v1")

CHECKPOINTS = set(range(5000, TOTAL_STEPS + 1, 5000))

CHECKPOINTS.update(
    [
        91000,
        92000,
        93000,
        94000,
    ]
)


def favorable_straight(state):
    """Identify low-speed, aligned straight driving."""

    speed = float(state[0])
    heading = abs(float(state[1]))
    offset = abs(float(state[2]))
    curvature = abs(float(state[3]))

    return (
        MIN_SPEED < speed < MAX_SPEED
        and heading < MAX_HEADING
        and offset < MAX_OFFSET
        and curvature < MAX_CURVATURE
    )


class BrakingPilotAgent(CompactQLearningAgent):
    """Apply a small braking penalty during learning only."""

    def __init__(self):

        super().__init__(
            learning_rate=0.1,
            discount_factor=0.99,
            seed=TRAINING_SEED,
            action_repeat=1,
        )

        self.interactions = 0
        self.checkpoints = {}

        self.actions = []
        self.penalties = []

        self.straight_observations = 0
        self.straight_brakes = 0
        self.total_brakes = 0

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
    ):

        penalty = 0.0

        if action == 4:
            self.total_brakes += 1

        if favorable_straight(state):

            self.straight_observations += 1

            if action == 4:

                penalty = BRAKING_PENALTY

                self.straight_brakes += 1

        # Modify only the reward supplied to Q-learning.
        training_reward = reward - penalty

        super().update(
            state,
            action,
            training_reward,
            next_state,
            terminated,
        )

        self.actions.append(int(action))
        self.penalties.append(float(penalty))

        self.interactions += 1

        if self.interactions in CHECKPOINTS:

            self.checkpoints[self.interactions] = self.q_table.copy()

            print(f"Checkpoint captured: {self.interactions:,}", flush=True)


class FrozenDiagnosticAgent(CompactQLearningAgent):
    """Measure greedy driving behavior without learning."""

    def __init__(self):

        super().__init__()

        self.actions = []
        self.speeds = []
        self.straight_observations = 0
        self.straight_brakes = 0

    def select_action(self, state, epsilon=0.0):

        assert epsilon == 0.0

        action = super().select_action(state, epsilon)

        self.actions.append(int(action))
        self.speeds.append(float(state[0]))

        if favorable_straight(state):

            self.straight_observations += 1

            if action == 4:
                self.straight_brakes += 1

        return action

    def update(self, *args, **kwargs):

        raise AssertionError("Unexpected evaluation update")

    def update_block(self, *args, **kwargs):

        raise AssertionError("Unexpected evaluation block update")


def evaluate_table(table, step):

    frozen = FrozenDiagnosticAgent()

    frozen.q_table = table.copy()

    original_table = frozen.q_table.copy()

    result = evaluate(
        frozen,
        episodes=1,
        track_seed=42,
        max_episode_steps=3000,
    )[0]

    assert np.array_equal(frozen.q_table, original_table)

    total = len(frozen.actions)

    brakes = frozen.actions.count(4)

    speeds = np.asarray(frozen.speeds)

    stationary = int(np.count_nonzero(speeds < 0.005))

    straight_rate = (
        frozen.straight_brakes / frozen.straight_observations
        if frozen.straight_observations
        else None
    )

    return {
        "training_steps": step,
        "coverage": float(result["track_completion"]),
        "reward": float(result["total_reward"]),
        "episode_steps": int(result["episode_steps"]),
        "valid_lap": bool(result["valid_lap"]),
        "crashed": bool(result["crashed"]),
        "timed_out": bool(result["timed_out"]),
        "off_track_events": int(result["off_track_events"]),
        "average_speed": float(speeds.mean()),
        "maximum_speed": float(speeds.max()),
        "braking_actions": brakes,
        "braking_rate": brakes / total,
        "stationary_rate": stationary / total,
        "straight_observations": frozen.straight_observations,
        "straight_brakes": frozen.straight_brakes,
        "straight_braking_rate": straight_rate,
    }


def score(row):

    return (
        int(row["valid_lap"]),
        row["coverage"],
        row["reward"],
    )


def show_result(label, row):

    print(f"\n===== {label} =====")

    print("Training steps:", row["training_steps"])
    print(f"Coverage: {100 * row['coverage']:.2f}%")
    print(f"Reward: {row['reward']:+.4f}")
    print("Episode steps:", row["episode_steps"])
    print("Valid lap:", row["valid_lap"])
    print("Crashed:", row["crashed"])
    print("Timed out:", row["timed_out"])
    print("Off-track events:", row["off_track_events"])

    print(f"Average speed: {100 * row['average_speed']:.2f}")

    print(f"Maximum speed: {100 * row['maximum_speed']:.2f}")

    print(f"Braking rate: {100 * row['braking_rate']:.2f}%")

    print(f"Stationary rate: {100 * row['stationary_rate']:.2f}%")

    print("Straight observations:", row["straight_observations"])

    print("Straight braking actions:", row["straight_brakes"])

    if row["straight_braking_rate"] is not None:

        print("Straight braking rate:", f"{100 * row['straight_braking_rate']:.2f}%")


def main():

    if OUTPUT.exists():

        raise FileExistsError(f"Experiment already exists: {OUTPUT}")

    assert TRACK_SEED == 42

    assert (BASELINE / "best_model.npz").exists()
    assert (BASELINE / "final_model.npz").exists()

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    agent = BrakingPilotAgent()

    print("\n" + "=" * 60)
    print("COMPACT Q-LEARNING BRAKING PILOT V1")
    print("=" * 60)

    print("Training steps:", TOTAL_STEPS)
    print("Training seed:", TRAINING_SEED)
    print("Track seed:", TRACK_SEED)
    print("Additional braking penalty:", BRAKING_PENALTY)
    print("Q-table shape:", agent.q_table.shape)
    print("Checkpoint count:", len(CHECKPOINTS))

    start = time.perf_counter()

    results = train(
        agent,
        total_steps=TOTAL_STEPS,
        max_episode_steps=3000,
        reward_shaping=False,
        action_repeat=1,
    )

    duration = time.perf_counter() - start

    assert agent.interactions == TOTAL_STEPS

    assert set(agent.checkpoints) == CHECKPOINTS

    assert np.all(np.isfinite(agent.q_table))

    agent.save(OUTPUT / "final_model.npz")

    # Correct the training-only reward statistics
    # to include the experimental agent-side penalty.
    for row in results:

        end = row["global_step"]
        beginning = end - row["episode_steps"]

        total_penalty = sum(agent.penalties[beginning:end])

        row["braking_penalty"] = total_penalty

        row["training_total_reward"] = row["total_reward"] - total_penalty

        row["shaping_total"] = -total_penalty

        row["braking_penalty_enabled"] = True

    save_results(results, OUTPUT / "training.csv")

    print("\n===== TRAINING COMPLETE =====")

    print(f"Duration: {duration:.2f} seconds")
    print("Episodes:", len(results))

    print("Nonzero Q-values:", np.count_nonzero(agent.q_table))

    print("Total brakes:", agent.total_brakes)

    print("Straight observations:", agent.straight_observations)

    print("Penalized brakes:", agent.straight_brakes)

    print("Total additional penalty:", round(sum(agent.penalties), 4))

    print("Training crashes:", sum(bool(r["crashed"]) for r in results))

    print("Training valid laps:", sum(bool(r["valid_lap"]) for r in results))

    completed = [r for r in results if r["episode_complete"]]

    best_episode = max(
        completed,
        key=lambda r: (
            int(r["valid_lap"]),
            r["track_completion"],
            r["total_reward"],
        ),
    )

    end = best_episode["global_step"]

    beginning = end - best_episode["episode_steps"]

    recording = {
        "mode": "Training replay",
        "experiment": "compact_braking_v1",
        "episode": int(best_episode["episode"]),
        "track_seed": TRACK_SEED,
        "training_seed": TRAINING_SEED,
        "start_interaction": int(beginning),
        "end_interaction": int(end),
        "coverage": float(best_episode["track_completion"]),
        "reward": float(best_episode["total_reward"]),
        "off_track_events": int(best_episode["off_track_events"]),
        "valid_lap": bool(best_episode["valid_lap"]),
        "crashed": bool(best_episode["crashed"]),
        "timed_out": bool(best_episode["timed_out"]),
        "actions": agent.actions[beginning:end],
    }

    with (OUTPUT / "best_training_replay.json").open("w", encoding="utf-8") as file:

        json.dump(recording, file)

    print("\n===== BEST TRAINING EPISODE =====")

    print("Episode:", recording["episode"])

    print(f"Coverage: {100 * recording['coverage']:.2f}%")

    print(f"Reward: {recording['reward']:+.4f}")
    print("Valid lap:", recording["valid_lap"])
    print("Crashed:", recording["crashed"])
    print("Timed out:", recording["timed_out"])

    print("\n===== FROZEN CHECKPOINT EVALUATION =====")

    evaluations = []

    for step, table in sorted(agent.checkpoints.items()):

        row = evaluate_table(table, step)

        evaluations.append(row)

        print(
            f"Step {step:6d} | "
            f"Coverage {100 * row['coverage']:6.2f}% | "
            f"Reward {row['reward']:+8.3f} | "
            f"Braking {100 * row['braking_rate']:6.2f}% | "
            f"Lap {row['valid_lap']}",
            flush=True,
        )

    save_results(evaluations, OUTPUT / "checkpoint_evaluation.csv")

    ranked = sorted(evaluations, key=score, reverse=True)

    best = ranked[0]

    best_step = best["training_steps"]

    best_agent = CompactQLearningAgent()

    best_agent.q_table = agent.checkpoints[best_step].copy()

    best_agent.save(OUTPUT / "best_model.npz")

    restored = CompactQLearningAgent()

    restored.load(OUTPUT / "best_model.npz")

    assert np.array_equal(restored.q_table, best_agent.q_table)

    print("\n===== TOP FIVE CHECKPOINTS =====")

    for rank, row in enumerate(ranked[:5], 1):

        print(
            f"{rank}. Step {row['training_steps']:6d} | "
            f"Coverage {100 * row['coverage']:.2f}% | "
            f"Reward {row['reward']:+.3f}"
        )

    # Compare against previously trained compact models.
    previous_best = CompactQLearningAgent()

    previous_best.load(BASELINE / "best_model.npz")

    previous_final = CompactQLearningAgent()

    previous_final.load(BASELINE / "final_model.npz")

    baseline_best = evaluate_table(previous_best.q_table, 25000)

    baseline_final = evaluate_table(previous_final.q_table, 100000)

    new_final = evaluations[-1]

    show_result("PREVIOUS BEST", baseline_best)
    show_result("NEW BEST", best)

    show_result("PREVIOUS FINAL 100K", baseline_final)
    show_result("NEW FINAL 100K", new_final)

    improvement = best["coverage"] - baseline_best["coverage"]

    print("\n===== PERFORMANCE COMPARISON =====")

    print("Best coverage difference:", f"{100 * improvement:+.2f} percentage points")

    print(
        "Final coverage difference:",
        f"{100 * (new_final['coverage'] - baseline_final['coverage']):+.2f} percentage points",
    )

    print("Best reward difference:", f"{best['reward'] - baseline_best['reward']:+.4f}")

    metadata = {
        "experiment": "compact_braking_v1",
        "algorithm": "Tabular Q-Learning",
        "discretization": "compact",
        "training_steps": TOTAL_STEPS,
        "training_seed": TRAINING_SEED,
        "track_seed": TRACK_SEED,
        "learning_rate": 0.1,
        "discount_factor": 0.99,
        "action_repeat": 1,
        "shared_reward_shaping": False,
        "training_only_braking_penalty": BRAKING_PENALTY,
        "minimum_speed": MIN_SPEED,
        "maximum_speed": MAX_SPEED,
        "maximum_heading": MAX_HEADING,
        "maximum_offset": MAX_OFFSET,
        "maximum_curvature": MAX_CURVATURE,
        "checkpoint_steps": sorted(CHECKPOINTS),
        "best_checkpoint": best_step,
        "best_result": best,
        "final_result": new_final,
        "baseline_best": baseline_best,
        "baseline_final": baseline_final,
        "training_duration_seconds": duration,
        "git_commit": commit,
        "git_dirty": dirty,
    }

    with (OUTPUT / "config.json").open("w", encoding="utf-8") as file:

        json.dump(metadata, file, indent=4)

    print("\n===== SAVED FILES =====")

    for path in sorted(OUTPUT.iterdir()):

        print(path)

    print("\nBraking experiment completed successfully.")


if __name__ == "__main__":

    main()
