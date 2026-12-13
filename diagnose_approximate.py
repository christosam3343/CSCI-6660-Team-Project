"""Seed-42 braking diagnostic for frozen approximate Q-learning pilot.

Run from the project root. No training, model writes, or evaluation file writes.
The forced-action trials are diagnostic interventions, not evaluation scores.
"""
from pathlib import Path

import numpy as np

from agents.approximate_q_learning import ApproximateQLearningAgent
from config import ACTION_NAMES, DISCOUNT_FACTOR
from environment.racing_env import RacingEnv

MODEL = Path(__file__).resolve().parent / "tests/fixtures/approximate_v4_pilot.npy"
WINDOW = 200
PULSE = 25


def rollout(agent, start=None, override=None, reference=None):
    env = RacingEnv(track_seed=42, max_episode_steps=3000)
    states, actions, rewards, coverage = [], [], [], []
    try:
        state, info = env.reset()
        for step in range(1, 3001):
            if start is not None and step == start:
                np.testing.assert_allclose(state, reference, rtol=0, atol=1e-6,
                                           err_msg="Replay did not reach the same starting observation")
            if start is not None and start <= step < start + PULSE:
                action = override
            else:
                action = agent.select_action(state, epsilon=0.0)
            states.append(np.array(state, copy=True))
            actions.append(action)
            state, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))
            coverage.append(float(info["track_completion"]))
            if terminated or truncated or (start is not None and step == start + WINDOW - 1):
                break
        if start is not None and len(actions) < start:
            raise RuntimeError("Episode ended before intervention")
        return (np.asarray(states), np.asarray(actions), np.asarray(rewards),
                np.asarray(coverage), info, float(state[0]))
    finally:
        env.close()


def describe(label, run, start):
    states, actions, rewards, coverage, info, final_speed = run
    lo = start - 1
    hi = min(lo + WINDOW, len(actions))
    values = rewards[lo:hi]
    gain = 100 * (coverage[hi - 1] - coverage[lo - 1])
    speed = states[hi, 0] if hi < len(states) else final_speed
    after = actions[lo + PULSE:hi]
    braking = f"{np.mean(after == 4):.0%}" if len(after) else "n/a"
    status = "window"
    if hi == len(actions):
        if info["crashed"]:
            status = "crash"
        elif info["valid_lap"]:
            status = "lap"
        elif info["timed_out"]:
            status = "timeout"
        elif hi < lo + WINDOW:
            status = "ended"
    discounted = values @ (DISCOUNT_FACTOR ** np.arange(len(values)))
    print(f"{label:14} {len(values):4} {gain:8.2f} {speed:8.4f} "
          f"{braking:>7} {discounted:8.3f} {status}")


def main():
    agent = ApproximateQLearningAgent()
    agent.load(MODEL)
    original = agent.weights.copy()
    base = rollout(agent)
    states, actions, rewards, coverage, info, _ = base
    print("Frozen pilot | seed 42 | exploration off")
    print("Steps:", len(actions), "Coverage:", f"{coverage[-1]:.2%}",
          "Reward:", round(float(rewards.sum()), 4), "Timeout:", info["timed_out"])
    print("Actions:", {name: int(sum(actions == i)) for i, name in ACTION_NAMES.items()})
    if not (len(actions) == 3000 and np.all(actions[:169] == 3)
            and np.all(actions[169:] == 4) and info["timed_out"]
            and np.isclose(coverage[-1], 0.13780918727915195)
            and np.all(states[233:, 0] <= 1e-6)):
        print("Pilot differs from archived trace. Stopping before intervention trials.")
        return
    print("Archived braking sequence reproduced.")
    print("Diagnostic only. Each trial forces 25 steps, then restores greedy control.")
    print("Gain = coverage percentage points. Speed = normalized final speed.")
    print("Brake% = after pulse. Return = discounted reward over up to 200 steps.")
    for start in (170, 234):
        obs = states[start - 1]
        print(f"\nStep {start} | observation:", obs)
        print("Q values:", {ACTION_NAMES[i]: round(float(q), 5)
                            for i, q in enumerate(agent.get_q_values(obs))})
        print("Trial          Steps  Gain_pp    Speed  Brake%   Return Outcome")
        describe("Unchanged", base, start)
        for action in range(5):
            trial = rollout(agent, start, action, obs)
            describe(ACTION_NAMES[action], trial, start)
    np.testing.assert_array_equal(original, agent.weights)
    print("\nDone. Model weights unchanged.")


if __name__ == "__main__":
    main()
