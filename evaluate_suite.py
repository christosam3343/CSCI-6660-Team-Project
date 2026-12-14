import argparse
import importlib
import json
from pathlib import Path
import re

from config import EVALUATION_SEED, MAX_EPISODE_STEPS

from evaluate import evaluate, summarize_results, print_summary

from train import RandomTestAgent, save_results

from agents.waypoint_baseline import WaypointBaseline

TRACK_SEEDS = (42, 43, 44)
EPISODES_PER_TRACK = 10


def evaluate_suite(
    agent_factory,
    agent_name,
    output_dir,
    seeds=TRACK_SEEDS,
    episodes_per_track=EPISODES_PER_TRACK,
    max_episode_steps=MAX_EPISODE_STEPS,
    action_repeat=None,
):

    if episodes_per_track < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use unique track seeds and a positive episode count")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    summaries = []

    for seed in seeds:

        print(f"\n--- {agent_name} | Track seed {seed} ---")

        # Create a fresh agent for each track
        agent = agent_factory()

        rows = evaluate(
            agent,
            episodes=episodes_per_track,
            max_episode_steps=max_episode_steps,
            track_seed=seed,
            action_repeat=action_repeat,
        )

        # Identify the agent and track in each result
        for row in rows:
            row["track_seed"] = seed
            row["agent"] = agent_name

        all_rows.extend(rows)

        # Calculate individual track statistics
        summary = summarize_results(rows, agent_name)

        summary["track_seed"] = seed

        summaries.append(summary)

        print_summary(summary)

    # Calculate combined statistics
    overall = summarize_results(all_rows, agent_name)

    overall["track_seed"] = "ALL"

    summaries.append(overall)

    # Save individual episode results
    save_results(all_rows, output_dir / "episodes.csv")

    # Save track-specific and overall statistics
    save_results(summaries, output_dir / "summary.csv")

    print("\n--- Overall ---")

    print_summary(overall)

    return all_rows, summaries


def compare_final(
    output_dir, seeds=TRACK_SEEDS, episodes_per_track=EPISODES_PER_TRACK, *, v3=False
):
    """Compare the waypoint controller and both learned agents."""

    if v3:
        from alignment_pilot import (
            CompactAlignmentAgent as Tabular,
            V3_OUTPUT as OUTPUT,
        )
    else:
        from alignment_pilot import AlignmentAgent as Tabular, OUTPUT

    from approx_alignment import AlignmentAgent as Approximate, OUT

    def tabular():
        agent = Tabular()
        agent.load(OUTPUT / "best_model.npz")
        return agent

    def approximate():
        agent = Approximate()
        agent.load(OUT / "best_model.npy")
        return agent

    controllers = [
        ("waypoint_final", WaypointBaseline),
        ("tabular_v3" if v3 else "tabular_alignment_final", tabular),
        ("approx_alignment_final", approximate),
    ]
    for name, factory in controllers:
        evaluate_suite(
            factory,
            name,
            Path(output_dir) / name,
            seeds=seeds,
            episodes_per_track=episodes_per_track,
        )


def main():

    parser = argparse.ArgumentParser(description="Multi-track racing evaluation")

    parser.add_argument(
        "--agent",
        required=True,
        help="final (V3), comparison (V2), waypoint, random, or module:ClassName",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Parent directory for CSV results"
    )

    parser.add_argument("--name")

    parser.add_argument("--model")

    parser.add_argument("--agent-kwargs", default="{}")

    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRACK_SEEDS))

    parser.add_argument("--episodes-per-track", type=int, default=EPISODES_PER_TRACK)

    args = parser.parse_args()

    if args.agent in ("comparison", "final"):

        if args.model or args.name or args.agent_kwargs != "{}":
            parser.error("Both comparisons use fixed controllers")

        folder = Path("results/reproduction")

        if args.agent == "final":
            folder = folder / "final"

        compare_final(
            args.output_dir or folder,
            args.seeds,
            args.episodes_per_track,
            v3=args.agent == "final",
        )

        return

    kwargs = json.loads(args.agent_kwargs)

    if not isinstance(kwargs, dict):
        parser.error("--agent-kwargs must be a JSON object")

    # Random baseline
    if args.agent == "random":

        name = args.name or "random"

        def factory():
            return RandomTestAgent(seed=EVALUATION_SEED)

    # Hand-coded baseline
    elif args.agent == "waypoint":

        name = args.name or "waypoint"

        def factory():
            return WaypointBaseline(**kwargs)

    # Reinforcement learning agents
    else:

        if ":" not in args.agent or not args.model or not args.name:
            parser.error(
                "Learned agents require module:ClassName, " "--model and --name"
            )

        if not Path(args.model).is_file():
            parser.error("Model file does not exist")

        module, cls = args.agent.split(":", 1)

        agent_class = getattr(importlib.import_module(module), cls)

        name = args.name

        def factory():

            agent = agent_class(**kwargs)

            agent.load(args.model)

            return agent

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        parser.error("Invalid output name")

    evaluate_suite(
        factory,
        name,
        (args.output_dir or Path("results/multi_track")) / name,
        seeds=args.seeds,
        episodes_per_track=args.episodes_per_track,
    )


if __name__ == "__main__":
    main()
