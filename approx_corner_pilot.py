"""Isolated speed/curvature pilot. Uses existing trainer and demo renderer."""
import argparse
import json
from pathlib import Path

import numpy as np
from agents.approximate_q_learning import ApproximateQLearningAgent
from config import (ACTION_NAMES, TRACK_SEED, TRAINING_SEED, MAX_EPISODE_STEPS,
                    EPSILON_START, EPSILON_END, EPSILON_DECAY_FRACTION)
from environment.racing_env import RacingEnv
from train import train

ROOT = Path(__file__).resolve().parent
BUDGET = 100_000
OUT = ROOT / "results" / "approx_speed_curve_100k"


class SpeedCurveAgent(ApproximateQLearningAgent):
    """Keep the raw block and redistribute one sixth of local energy to speed x bend."""
    SPEED_GRID = np.linspace(0., 1., 51)
    FEATURE_SIZE = ApproximateQLearningAgent.FEATURE_SIZE + 51 * 9
    FEATURE_VERSION = "speed-curve-51x9"

    def features(self, state):
        base = super().features(state)
        speed = self._basis(float(state[0]), self.SPEED_GRID, 0.02)
        bend = self._basis(float(state[3]), self.SIGNED_CENTERS, 0.18)
        return np.concatenate((base[:6], base[6:] * np.sqrt(5 / 6),
                               np.outer(speed, bend).ravel() / np.sqrt(6)))


def check():
    if (TRACK_SEED, TRAINING_SEED, MAX_EPISODE_STEPS) != (42, 123, 3000):
        raise ValueError("Expected track 42, RNG 123 and 3000 steps")
    old = ApproximateQLearningAgent()
    new = SpeedCurveAgent()
    for v in (0., .5518, .5703, 1.):
        for c in (-1., 0., .9756, 1.):
            s = np.array([v, -.28, -.42, c, .42])
            x, y = old.features(s), new.features(s)
            assert y.shape == (1465,) and np.isfinite(y).all()
            np.testing.assert_allclose(y[:6], x[:6])
            np.testing.assert_allclose(y @ y, x @ x, atol=1e-12)
    s = np.array([.5518, -.28, -.42, .9756, .42])
    t = s.copy()
    t[0] = .5703
    def similarity(agent):
        x, y = agent.features(s), agent.features(t)
        return (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
    assert similarity(new) < similarity(old)
    print(f"Speed-only similarity at fixed bend: {similarity(old):.6f} -> {similarity(new):.6f}")
    new.update(s, 2, 1., t, False)
    np.testing.assert_allclose(new.weights[2], new.learning_rate * new.features(s))
    assert np.count_nonzero(new.weights[[0, 1, 3, 4]]) == 0
    print("Feature and update checks passed.")


def evaluate(agent):
    env = RacingEnv(track_seed=42, max_episode_steps=3000)
    before = agent.weights.copy()
    counts = [0] * 5
    first = {}
    stopped = 0
    try:
        state, _ = env.reset()
        for step in range(1, 3001):
            a = agent.select_action(state, epsilon=0.)
            counts[a] += 1
            first.setdefault(ACTION_NAMES[a], step)
            stopped += int(state[0] <= 1e-6)
            state, _, done, timeout, info = env.step(a)
            if done or timeout:
                break
        np.testing.assert_array_equal(before, agent.weights)
        return dict(coverage=float(info["track_completion"]), reward=float(info["total_reward"]),
                    steps=step, stopped_steps=stopped, first_action_steps=first,
                    actions={ACTION_NAMES[i]: n for i, n in enumerate(counts)},
                    off_track_events=int(info["off_track_events"]), crashed=bool(info["crashed"]),
                    timed_out=bool(info["timed_out"]), valid_lap=bool(info["valid_lap"]))
    finally:
        env.close()


def pilot():
    check()
    if OUT.exists():
        raise SystemExit(f"Existing folder protected: {OUT}. Use --demo for saved weights.")
    baseline = ApproximateQLearningAgent()
    baseline.load(ROOT / "tests/fixtures/approximate_v4_pilot.npy")
    reference = evaluate(baseline)
    print("Archived pilot:", reference)
    if reference["actions"]["Brake"] != 2831 or not np.isclose(reference["coverage"], 39/283):
        raise SystemExit("Archived trajectory changed. Stopping before training.")
    agent = SpeedCurveAgent(seed=123, learning_rate=.01)
    OUT.mkdir(parents=True, exist_ok=False)
    settings = dict(version=agent.FEATURE_VERSION, steps=BUDGET, seed=123, track_seed=42,
                    learning_rate=.01, discount=agent.discount_factor, reward_shaping=False,
                    epsilon_schedule=[EPSILON_START, EPSILON_END, EPSILON_DECAY_FRACTION],
                    speed_width=.02, curve_width=.18, pair_energy=1/6, evaluation_epsilon=0.)
    (OUT / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    train(agent, total_steps=BUDGET, results_path=OUT / "training.csv", reward_shaping=False)
    agent.save(OUT / "model.npy")
    frozen = SpeedCurveAgent()
    frozen.load(OUT / "model.npy")
    np.testing.assert_array_equal(agent.weights, frozen.weights)
    report = {"original": reference, "speed_curve": evaluate(frozen)}
    summary = json.dumps(report, indent=2)
    (OUT / "comparison.json").write_text(summary, encoding="utf-8")
    print(summary)


def demo():
    from demo_approximate import DecisionRenderer, pygame
    agent = SpeedCurveAgent()
    agent.load(OUT / "model.npy")
    env = RacingEnv(track_seed=42, max_episode_steps=3000)
    renderer = None
    try:
        state, info = env.reset()
        renderer = DecisionRenderer(env)
        pygame.display.set_caption(f"Approximate Q-Learning | Speed + curvature | Seed 42")
        finished = False
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE and not finished:
                    renderer.paused = not renderer.paused
                elif event.key == pygame.K_f:
                    renderer.rate = 5 if renderer.rate == 1 else 1
                elif event.key == pygame.K_r:
                    state, info = env.reset()
                    renderer.decision = None
                    renderer.paused = finished = False
                    renderer.rate = 1
            if not finished and not renderer.paused:
                for _ in range(renderer.rate):
                    values = agent.get_q_values(state)
                    action = agent.select_action(state, epsilon=0.0)
                    renderer.decision = (values, action)
                    state, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        finished = True
                        print(f"Steps {info['steps']} | Coverage {info['track_completion']:.2%} "
                              f"| Reward {info['total_reward']:+.4f} | Valid lap {info['valid_lap']} "
                              f"| Crashed {info['crashed']} | Timeout {info['timed_out']}")
                        break
            name = ACTION_NAMES[renderer.decision[1]] if renderer.decision else "Ready"
            renderer.render(steps=info["steps"], state=state, info=info, action_name=name)
    finally:
        env.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--train", action="store_true")
    modes.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.train:
        pilot()
    else:
        demo()
