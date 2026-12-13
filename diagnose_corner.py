"""Seed-42 controller handoffs. Diagnostic trials only, never evaluation scores."""
from pathlib import Path

import numpy as np

from config import ACTION_NAMES, SPEED_NORMALIZER
from agents.approximate_q_learning import ApproximateQLearningAgent
from agents.waypoint_baseline import WaypointBaseline
from environment.racing_env import RacingEnv

WEIGHTS = Path(__file__).resolve().parent / "tests/fixtures/approximate_v4_pilot.npy"
TARGET = 0.20  # Progress marker beyond the first turn, not a completed lap.
LIMIT = 800


def approach(agent):
    env = RacingEnv(track_seed=42)
    try:
        state, _ = env.reset()
        baseline = WaypointBaseline()
        baseline.bind_environment(env)
        observations = {}
        first = {}
        for step in range(1, 235):
            observations[step] = state.copy()
            predicted = agent.select_action(state, epsilon=0.0)
            other = baseline.select_action(state)
            if predicted != (3 if step < 170 else 4):
                raise RuntimeError(f"Pilot differs from archived run at step {step}")
            if predicted != other:
                first.setdefault("disagreement", step)
            if other == 4:
                first.setdefault("waypoint requests brake", step)
            if other in (1, 2):
                first.setdefault("waypoint requests steer", step)
            if abs(state[3]) > 0.05:
                first.setdefault("curvature exceeds 0.05", step)
            state, _, done, timeout, _ = env.step(predicted)
            if done or timeout:
                raise RuntimeError("Unexpected early episode end")
        print("On the frozen agent's trajectory (before each action):")
        for label, step in first.items():
            print(f"  First {label}: step {step}")
        return observations, first
    finally:
        env.close()


def trial(agent, start, expected):
    env = RacingEnv(track_seed=42)
    try:
        state, _ = env.reset()
        driver = WaypointBaseline()
        driver.bind_environment(env)
        outcome = "limit"
        for step in range(1, LIMIT + 1):
            if step < start:
                action = agent.select_action(state, epsilon=0.0)
            else:
                action = driver.select_action(state)
            if step == start:
                np.testing.assert_allclose(state, expected, rtol=0, atol=1e-6)
                speed = float(state[0]) * SPEED_NORMALIZER
                frozen = ACTION_NAMES[agent.select_action(state, epsilon=0.0)]
                takeover = ACTION_NAMES[action]
            state, _, done, timeout, info = env.step(action)
            if info["crashed"] or info["off_track_events"]:
                outcome = "crash" if info["crashed"] else "off track"
                break
            if info["track_completion"] >= TARGET:
                outcome = "reached 20%"
                break
            if done or timeout:
                outcome = "ended"
                break
        if step < start:
            raise RuntimeError("Episode ended before scheduled handoff")
        print(f"{start:4} {speed:7.2f} {frozen:12} {takeover:12} "
              f"{step:4} {info['track_completion']:8.2%}  {outcome}")
        return outcome == "reached 20%"
    finally:
        env.close()


def main():
    agent = ApproximateQLearningAgent()
    agent.load(WEIGHTS)
    before = agent.weights.copy()
    observations, first = approach(agent)
    starts = sorted({1, 80, 100, 120, 140, 150, 160, 170, 234, *first.values()})
    print("\nDiagnostic only: frozen policy up to handoff, waypoint thereafter.")
    print("Step   Speed Frozen       Waypoint      End Coverage  Outcome")
    reached = [s for s in starts if trial(agent, s, observations[s])]
    np.testing.assert_array_equal(agent.weights, before)
    print("Handoffs reaching 20% without leaving the road:", reached)
    print("Model weights unchanged. No files written.")


if __name__ == "__main__":
    main()