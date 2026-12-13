"""Controlled training-only inactivity experiment with a recorded training replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from approx_corner_pilot import SpeedCurveAgent, evaluate, OUT as PREVIOUS, check
from config import (ACTION_NAMES, SIMULATION_FPS, SPEED_NORMALIZER,
                    EPSILON_START, EPSILON_END, EPSILON_DECAY_FRACTION)
from environment.racing_env import RacingEnv
from train import get_epsilon

OUT = Path(__file__).resolve().parent / "results" / "approx_inactivity_100k"
BUDGET = 100_000
GRACE = 50
MIN_SPEED = 0.5  # simulator units per second
COST = 0.01      # one additional ordinary time penalty per inactive step


def adjust(streak, speed, on_road):
    streak = streak + 1 if on_road and speed < MIN_SPEED else 0
    return streak, COST if streak > GRACE else 0.0


def environment():
    return RacingEnv(track_seed=42, max_episode_steps=3000)


def save(name, data):
    with (OUT / name).open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def summary(info):
    return dict(steps=int(info["steps"]), coverage=float(info["track_completion"]),
                reward=float(info["total_reward"]), off_track=int(info["off_track_events"]),
                crashed=bool(info["crashed"]), timeout=bool(info["timed_out"]),
                valid_lap=bool(info["valid_lap"]))


def verify(record, info):
    actual = summary(info)
    for key, value in actual.items():
        if not np.isclose(value, record["summary"][key], rtol=0, atol=1e-7):
            raise RuntimeError(f"Replay mismatch for {key}: {value}")
    print("Training replay verified:", actual)


def replay_check(record):
    env = environment()
    try:
        env.reset()
        for i, a in enumerate(record["actions"], 1):
            _, _, term, trunc, info = env.step(a)
            if (term or trunc) != (i == len(record["actions"])):
                raise RuntimeError(f"Replay length mismatch at step {i}")
        verify(record, info)
    finally:
        env.close()


def baseline():
    check()
    assert SIMULATION_FPS == GRACE
    assert adjust(49, 0., True) == (50, 0.)
    assert adjust(50, 0., True) == (51, COST)
    assert adjust(70, MIN_SPEED, True) == (0, 0.)
    assert adjust(70, 0., False) == (0, 0.)
    old = SpeedCurveAgent()
    old.load(PREVIOUS / "model.npy")
    stats = evaluate(old)
    print("Previous frozen model:", stats)
    if stats["stopped_steps"] != 2739 or stats["actions"]["Steer left"] != 2802:
        raise RuntimeError("Previous run differs. Check the pilot weights and environment.")
    print("Baseline and inactivity checks passed.")
    return stats


def train_pilot():
    if OUT.exists():
        raise SystemExit(f"Existing run protected: {OUT}")
    previous = baseline()
    agent = SpeedCurveAgent(seed=123, learning_rate=.01)
    OUT.mkdir(parents=True, exist_ok=False)
    save("config.json", dict(track=42, seed=123, steps=BUDGET, learning_rate=.01,
         discount=agent.discount_factor, features=agent.FEATURE_VERSION,
         grace_steps=GRACE, speed_below=MIN_SPEED, cost=COST, on_road_only=True,
         epsilon=[EPSILON_START, EPSILON_END, EPSILON_DECAY_FRACTION],
         evaluation_epsilon=0., shared_reward_shaping=False,
         replay_selection="Highest coverage complete episode, then highest raw reward"))
    env = environment()
    best = None
    total = episode = penalties = 0
    try:
        with (OUT / "training.csv").open("x", newline="", encoding="utf-8") as f:
            writer = None
            while total < BUDGET:
                episode += 1
                state, _ = env.reset()
                start = total
                actions, values = [], []
                streak = count = 0
                while total < BUDGET:
                    eps = get_epsilon(total, BUDGET)
                    action = int(agent.select_action(state, epsilon=eps))
                    actions.append(action)
                    values.append(agent.get_q_values(state).tolist())
                    nxt, raw, term, trunc, info = env.step(action)
                    streak, cost = adjust(streak, float(nxt[0]) * SPEED_NORMALIZER,
                                          not info["off_track"])
                    count += int(cost > 0)
                    agent.update(state, action, raw - cost, nxt, term)
                    total += 1
                    state = nxt
                    if term or trunc:
                        break
                penalties += count
                stats = summary(info)
                complete = bool(term or trunc)
                row = dict(episode=episode, global_step=total, complete=complete,
                           **stats, penalized_steps=count, training_reward=stats["reward"] - count*COST,
                           epsilon_start=get_epsilon(start, BUDGET), epsilon_end=eps)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rank = (stats["coverage"], stats["reward"])
                if complete and (best is None or rank > best):
                    best = rank
                    recording = dict(episode=episode, start=start, summary=stats,
                                     actions=actions, values=values)
                print(f"Episode {episode} | {total}/{BUDGET} | {stats['coverage']:.2%} "
                      f"| Raw reward {stats['reward']:+.2f} | Penalized steps {count}", flush=True)
    finally:
        env.close()
    agent.save(OUT / "model.npy")
    save("replay.json", recording)
    frozen = SpeedCurveAgent()
    frozen.load(OUT / "model.npy")
    np.testing.assert_array_equal(agent.weights, frozen.weights)
    report = dict(previous_frozen=previous, inactivity_frozen=evaluate(frozen),
                  training_penalized_steps=penalties, replay_episode=recording["episode"],
                  training_replay=recording["summary"])
    save("comparison.json", report)
    print(json.dumps(report, indent=2))
    replay_check(load("replay.json"))


def show(replay):
    from demo_approximate import DecisionRenderer, pygame, DARK, MINT
    from config import WINDOW_WIDTH

    class ReplayRenderer(DecisionRenderer):
        def draw_telemetry(self, state, info, action_name):
            super().draw_telemetry(state, info, action_name)
            x = WINDOW_WIDTH - self.sidebar_width + 24
            epsilon = get_epsilon(record["start"] + max(index - 1, 0), BUDGET)
            for y, text in [(375, f"Training replay  |  Episode {record['episode']}"),
                            (614, f"Recorded action  |  Epsilon {epsilon:.1%}")]:
                self.screen.fill(DARK, (x, y-2, self.sidebar_width-48, 29))
                self.screen.blit(self.small.render(text, True, MINT), (x+10, y))

    if replay:
        record = load("replay.json")
    else:
        agent = SpeedCurveAgent()
        agent.load(OUT / "model.npy")
    env = environment()
    index = 0
    renderer = None
    try:
        state, info = env.reset()
        renderer = ReplayRenderer(env) if replay else DecisionRenderer(env)
        pygame.display.set_caption(f"Approximate Q-Learning | Inactivity | {'Training replay' if replay else 'Frozen model'} | Seed 42")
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
                    index = 0
                    renderer.decision = None
                    renderer.paused = finished = False
                    renderer.rate = 1
            if not finished and not renderer.paused:
                for _ in range(renderer.rate):
                    if replay:
                        values = record["values"][index]
                        action = record["actions"][index]
                        index += 1
                    else:
                        values = agent.get_q_values(state)
                        action = agent.select_action(state, epsilon=0.0)
                    renderer.decision = (values, action)
                    state, _, terminated, truncated, info = env.step(action)
                    if replay and (terminated or truncated) != (index == len(record["actions"])):
                        raise RuntimeError("Recorded and simulated episode lengths differ")
                    if terminated or truncated:
                        if replay:
                            verify(record, info)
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
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "train", "replay", "demo", "verify"):
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if args.check:
        baseline()
    elif args.train:
        train_pilot()
    elif args.verify:
        replay_check(load("replay.json"))
    else:
        show(args.replay)
