import csv

import numpy as np
import pytest

from environment.racing_env import RacingEnv
from environment.track import get_track_coordinates
from agents.waypoint_baseline import WaypointBaseline
from evaluate_suite import evaluate_suite


def test_multiple_fixed_tracks():

    for seed in [42, 43, 44]:

        env = RacingEnv(track_seed=seed)

        try:
            state, info = env.reset()

            first_track = get_track_coordinates(env).copy()

            assert info["track_seed"] == seed

            env.step(3)

            state, info = env.reset()

            second_track = get_track_coordinates(env)

            np.testing.assert_allclose(first_track, second_track)

            assert info["track_seed"] == seed

        finally:
            env.close()


def test_different_track_geometries():

    tracks = {}

    for seed in [42, 43, 44]:

        env = RacingEnv(track_seed=seed)

        try:
            env.reset()

            tracks[seed] = get_track_coordinates(env).copy()

        finally:
            env.close()

    assert not np.array_equal(tracks[42], tracks[43])

    assert not np.array_equal(tracks[42], tracks[44])

    assert not np.array_equal(tracks[43], tracks[44])


def test_fixed_seed_enforcement():

    env = RacingEnv(track_seed=43)

    try:
        env.reset(seed=43)

        with pytest.raises(ValueError):
            env.reset(seed=44)

    finally:
        env.close()


def test_waypoint_requires_environment():

    agent = WaypointBaseline()

    state = np.zeros(5, dtype=np.float32)

    with pytest.raises(RuntimeError):

        agent.select_action(state)


def test_waypoint_valid_actions():

    env = RacingEnv(track_seed=42)

    agent = WaypointBaseline()

    try:
        agent.bind_environment(env)

        state, info = env.reset()

        for _ in range(100):

            action = agent.select_action(state)

            assert env.action_space.contains(action)

            state, reward, terminated, truncated, info = env.step(action)

            assert info["track_seed"] == 42

            if terminated or truncated:
                break

    finally:
        env.close()


def test_multi_track_evaluation(tmp_path):

    rows, summaries = evaluate_suite(
        agent_factory=WaypointBaseline,
        agent_name="waypoint_test",
        output_dir=tmp_path,
        seeds=[42, 43, 44],
        episodes_per_track=1,
    )

    # Three evaluation episodes
    assert len(rows) == 3

    # Three track summaries and one overall summary
    assert len(summaries) == 4

    # Verify all tracks were evaluated
    assert {row["track_seed"] for row in rows} == {42, 43, 44}

    # Verify successful autonomous driving
    assert all(row["valid_lap"] for row in rows)

    # Verify overall summary
    assert summaries[-1]["track_seed"] == "ALL"

    # Verify output files
    episodes_file = tmp_path / "episodes.csv"
    summary_file = tmp_path / "summary.csv"

    assert episodes_file.exists()
    assert summary_file.exists()

    # Verify CSV episode count
    with episodes_file.open(newline="", encoding="utf-8") as file:

        saved_rows = list(csv.DictReader(file))

    assert len(saved_rows) == 3
