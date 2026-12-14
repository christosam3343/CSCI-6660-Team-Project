"""Train the approximate agent with the existing shared train.train loop."""
import argparse
import json
from pathlib import Path
import numpy as np
from agents.approximate_q_learning import ApproximateQLearningAgent
from config import TRACK_SEED, TRAINING_SEED, MAX_EPISODE_STEPS
from environment.racing_env import RacingEnv
from train import train


def evaluate(agent, trace_path):
    import csv
    initial = agent.weights.copy()
    counts = np.zeros(5, dtype=int)
    env = RacingEnv(track_seed=42, max_episode_steps=MAX_EPISODE_STEPS)
    names = ['noop', 'right', 'left', 'accelerate', 'brake']
    try:
        state, info = env.reset()
        with trace_path.open('x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'speed', 'heading_error', 'track_offset', 'curvature',
                             'boundary_proximity', *['q_' + a for a in names], 'action',
                             'reward', 'coverage', 'off_track_events', 'off_track_steps',
                             'crashed', 'timed_out', 'terminated', 'truncated'])
            for step in range(1, MAX_EPISODE_STEPS + 1):
                s = np.asarray(state).copy()
                q = agent.get_q_values(s)
                a = agent.select_action(s, epsilon=0.0)
                counts[a] += 1
                state, reward, terminated, truncated, info = env.step(a)
                writer.writerow([step, *s, *q, names[a], reward, info['track_completion'],
                                 info['off_track_events'], info['off_track_steps'], info['crashed'],
                                 info['timed_out'], terminated, truncated])
                if terminated or truncated:
                    break
        np.testing.assert_array_equal(agent.weights, initial)
        summary = {k: info[k] for k in ('track_completion', 'total_reward', 'valid_lap',
                   'off_track_events', 'off_track_steps', 'crashed', 'timed_out')}
        summary['actions'] = dict(zip(names, counts.tolist()))
        summary['weight_norm'] = float(np.linalg.norm(agent.weights))
        print('Frozen seed-42 evaluation:', summary)
        return summary
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--learning-rate', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=TRAINING_SEED)
    p.add_argument('--name', required=True)
    p.add_argument('--reward-shaping', action='store_true',
                   help='Enable shared reward shaping during training only')
    args = p.parse_args()
    if args.steps <= 0 or TRACK_SEED != 42:
        p.error('Positive steps and training track 42 required')
    if not args.name or any(not (c.isalnum() or c in '_-') for c in args.name):
        p.error('Use a simple run name containing letters, digits, underscores or hyphens')
    model = Path('models') / (args.name + '.npy')
    results = Path('results') / (args.name + '_training.csv')
    trace = Path('results') / (args.name + '_diagnostic.csv')
    metadata = Path('results') / (args.name + '_config.json')
    for path in (model, results, trace, metadata):
        if path.exists():
            p.error(f'Output already exists: {path}; use a new run name')
        path.parent.mkdir(parents=True, exist_ok=True)
    agent = ApproximateQLearningAgent(seed=args.seed, learning_rate=args.learning_rate)
    train(agent, total_steps=args.steps, results_path=results,
          reward_shaping=args.reward_shaping)
    agent.save(model)
    frozen = ApproximateQLearningAgent(seed=456, learning_rate=args.learning_rate)
    frozen.load(model)
    np.testing.assert_array_equal(agent.weights, frozen.weights)
    summary = evaluate(frozen, trace)
    record = {'name': args.name, 'steps': args.steps, 'seed': args.seed, 'track_seed': 42,
              'learning_rate': args.learning_rate, 'discount_factor': float(agent.discount_factor),
              'feature_version': agent.FEATURE_VERSION, 'weight_shape': list(agent.weights.shape),
              'reward_shaping': args.reward_shaping,
              'evaluation': summary}
    with metadata.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


if __name__ == '__main__':
    main()
