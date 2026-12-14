"""Linear approximate Q-learning with overlapping alignment features on seed 42."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from agents.approximate_q_learning import ApproximateQLearningAgent
from environment.racing_env import RacingEnv
from config import ACTION_NAMES, SPEED_NORMALIZER, SIMULATION_FPS
from train import get_epsilon

OUT = Path(__file__).resolve().parent / "results" / "approx_alignment_100k"
BUDGET, INTERVAL, REPEAT = 100000, 5000, 3
GRACE = 50
MIN_SPEED = 0.5
COST = 0.01

def adjust(streak, speed, on_road):
    streak = streak + 1 if on_road and speed < MIN_SPEED else 0
    return streak, COST if streak > GRACE else 0.0

def environment():
    return RacingEnv(track_seed=42, max_episode_steps=3000)

def save(name, data):
    with (OUT / name).open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)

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

def load(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def transform(obs, prev=None):
    v, heading, offset, curve, _ = map(float, obs)
    drift = 0. if prev is None else offset - float(prev[2])
    error = -np.pi * heading + .40 * offset + .35 * curve + 2 * drift
    return (v, max(-1., min(1., error)), offset, curve, drift)


class AlignmentAgent(ApproximateQLearningAgent):
    # Match the live demo when the shared evaluator drives this agent.
    action_repeat = REPEAT
    transform_state = staticmethod(transform)

    # Each action shares weights across states with the same partial features.
    FEATURE_SIZE = 5*5 + 5*3 + 5*3 + 5*3 + 5*5*3 + 5*5*3*3*3

    def features(self, state):
        v, e, o, c, d = state
        speed = sum(v >= t for t in (.05, .18, .28, .38))
        error = sum(e >= t for t in (-.25, -.08, .08, .25))
        offset = int(o >= -.55) + int(o >= .55)
        curve = int(c >= -.20) + int(c >= .20)
        drift = int(d >= -.002) + int(d >= .002)
        pair = speed*5 + error
        triple = pair*3 + curve
        phi = np.zeros(self.FEATURE_SIZE)
        phi[[pair, 25+error*3+offset, 40+error*3+drift, 55+speed*3+curve,
             70+triple, 145+triple*9+offset*3+drift]] = np.sqrt(
                 [.18, .12, .12, .08, .20, .30])
        return phi


def feedback(s, nxt, cost):
    v, e, o, c, _ = map(abs, nxt)
    return (.20*(abs(s[1])-e) - .025*e - .010*o
            - .040*abs(v-(.30-.12*c)) - cost
            - (.03 if c > .20 and v > .35 else 0.))


def evaluate(agent):
    before = agent.weights.copy()
    env = environment()
    try:
        raw, _ = env.reset()
        state = transform(raw)
        stopped = 0
        for i in range(3000):
            if i % REPEAT == 0:
                action = int(agent.select_action(state, epsilon=0.))
            prev = float(raw[2])
            raw, _, term, trunc, info = env.step(action)
            state = transform(raw, (0, 0, prev))
            stopped += int(state[0] <= 1e-6)
            if term or trunc:
                break
        np.testing.assert_array_equal(before, agent.weights)
        return dict(**summary(info), stopped_after_steps=stopped)
    finally:
        env.close()


def check():
    assert SIMULATION_FPS == 50 and SPEED_NORMALIZER == 100
    a = AlignmentAgent(seed=123, learning_rate=.15)
    s = transform([.2, 0, 0, 0, 0])
    t = transform([.2, 0, .01, 0, .01], [0, 0, 0, 0, 0])
    assert s[-1] == 0 and t[-1] == .01
    x, y = a.features(s), a.features(t)
    assert x.shape == (820,) and 0 < x @ y < 1
    np.testing.assert_allclose(x @ x, 1.)
    a.update(s, 2, 1., t, True)
    np.testing.assert_allclose(a.get_q_values(s)[2], .15)
    assert a.get_q_values(t)[2] > 0
    print("Feature sharing and update checks passed.")
    print("Untrained environment check:", evaluate(a))


def rank(row):
    return row["valid_lap"], row["coverage"], row["reward"]


def train_pilot():
    OUT.mkdir(parents=True, exist_ok=False)
    agent = AlignmentAgent(seed=123, learning_rate=.15)
    gamma = agent.discount_factor
    save("config.json", dict(seed=123, track=42, steps=BUDGET, repeat=REPEAT,
         interval=INTERVAL, gamma=gamma, learning_rate=.15, evaluation_epsilon=0.,
         selection="Valid lap, then coverage, then raw reward on training track 42",
         shaping="Alignment, speed, offset and inactivity during training only"))
    rows, checkpoints = [], []
    total = 0
    recording = best = None
    env = environment()
    try:
        while total < BUDGET:
            raw, _ = env.reset()
            state = transform(raw)
            actions, values, epsilons = [], [], []
            start, streak = total, 0
            while total < BUDGET:
                eps = float(get_epsilon(total, BUDGET))
                action = int(agent.select_action(state, epsilon=eps))
                q = agent.get_q_values(state).tolist()
                initial = state
                reward, discount = 0., 1.
                for _ in range(REPEAT):
                    prev = float(raw[2])
                    raw, r, term, trunc, info = env.step(action)
                    nxt = transform(raw, (0, 0, prev))
                    streak, cost = adjust(streak, nxt[0]*SPEED_NORMALIZER, not info["off_track"])
                    reward += discount * (float(r) + feedback(state, nxt, cost))
                    discount *= gamma
                    state = nxt
                    actions.append(action)
                    values.append(q)
                    epsilons.append(eps)
                    total += 1
                    if term or trunc or total % INTERVAL == 0:
                        break
                agent.discount_factor = discount
                agent.update(initial, action, reward, state, term)
                agent.discount_factor = gamma
                if total % INTERVAL == 0:
                    frozen = AlignmentAgent(seed=123)
                    frozen.weights[:] = agent.weights
                    row = dict(step=total, **evaluate(frozen))
                    checkpoints.append(row)
                    if best is None or rank(row) > rank(best):
                        best = row
                        frozen.save(OUT / "best_model.npy")
                    print(f"Frozen {total:,} | {row['coverage']:.2%} | Reward {row['reward']:+.2f} | Best {best['coverage']:.2%}", flush=True)
                if term or trunc:
                    break
            stats = summary(info)
            rows.append(dict(episode=len(rows)+1, step=total, complete=bool(term or trunc), **stats))
            if (term or trunc) and (recording is None or rank(stats) > rank(recording["summary"])):
                recording = dict(episode=len(rows), start=start, summary=stats,
                                 actions=actions, values=values, epsilons=epsilons)
    finally:
        env.close()
    agent.save(OUT / "final_model.npy")
    for name, data in [("training.csv", rows), ("checkpoints.csv", checkpoints)]:
        with (OUT / name).open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    save("replay.json", recording)
    save("comparison.json", dict(best=best, final=checkpoints[-1],
         replay_episode=recording["episode"], training_replay=recording["summary"]))
    verify_all()


def verify_all():
    report = load("comparison.json")
    for key in ("best", "final"):
        agent = AlignmentAgent()
        agent.load(OUT / (key + "_model.npy"))
        expected = report[key].copy()
        step = expected.pop("step")
        actual = evaluate(agent)
        for k, v in actual.items():
            np.testing.assert_allclose(v, expected[k], atol=1e-7, rtol=0)
        print(key, step, actual)
    replay_check(load("replay.json"))


def print_results(info, record=None):
    actual = summary(info)
    if record is None:
        title = "FROZEN MODEL  |  EXPLORATION OFF"
        expected = load("comparison.json")["best"]
    else:
        title = f"TRAINING REPLAY  |  EPISODE {record['episode']}"
        expected = record["summary"]

    print(f"\n===== {title} =====")
    print(f"Steps: {actual['steps']}")
    print(f"Track coverage: {actual['coverage']:.2%}")
    print(f"Total reward: {actual['reward']}")
    print(f"Off-track events: {actual['off_track']}")
    print(f"Crashed: {actual['crashed']}")
    print(f"Timed out: {actual['timeout']}")
    print(f"Valid lap: {actual['valid_lap']}")
    for key, value in actual.items():
        if not np.isclose(value, expected[key], rtol=0, atol=1e-7):
            raise RuntimeError(f"{title} mismatch for {key}: expected {expected[key]}, got {value}")
    print("Results verified successfully.")


def show(replay):
    from demo_approximate import DecisionRenderer, pygame, DARK, MINT
    from config import WINDOW_WIDTH

    class ReplayRenderer(DecisionRenderer):
        def draw_telemetry(self, state, info, action_name):
            super().draw_telemetry(state, info, action_name)
            x = WINDOW_WIDTH - self.sidebar_width + 24
            epsilon = record["epsilons"][max(index - 1, 0)]
            for y, text in [(375, f"Training replay  |  Episode {record['episode']}"),
                            (614, f"Recorded action  |  Epsilon {epsilon:.1%}")]:
                self.screen.fill(DARK, (x, y-2, self.sidebar_width-48, 29))
                self.screen.blit(self.small.render(text, True, MINT), (x+10, y))

    if replay:
        record = load("replay.json")
    else:
        agent = AlignmentAgent()
        agent.load(OUT / "best_model.npy")
    env = environment()
    index = 0
    previous = None
    renderer = None
    try:
        state, info = env.reset()
        renderer = ReplayRenderer(env) if replay else DecisionRenderer(env)
        pygame.display.set_caption(f"Approximate Q-Learning | Alignment | {'Training replay' if replay else 'Frozen model'} | Seed 42")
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
                    previous = None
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
                        if index % REPEAT == 0:
                            features = transform(state, previous)
                            values = agent.get_q_values(features)
                            action = agent.select_action(features, epsilon=0.0)
                        previous = (0, 0, float(state[2]))
                        index += 1
                    renderer.decision = (values, action)
                    state, _, terminated, truncated, info = env.step(action)
                    if replay and (terminated or truncated) != (index == len(record["actions"])):
                        raise RuntimeError("Recorded and simulated episode lengths differ")
                    if terminated or truncated:
                        finished = True
                        print_results(info, record if replay else None)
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
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Directory to train into or load checkpoints from")
    args = parser.parse_args()
    OUT = args.output_dir
    if args.check:
        check()
    elif args.train:
        train_pilot()
    elif args.verify:
        verify_all()
    else:
        show(args.replay)
