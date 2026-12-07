import pytest

from evaluate import evaluate, summarize_results
from train import RandomTestAgent


def test_evaluation_episode_count():

    agent = RandomTestAgent()

    results = evaluate(
        agent,
        episodes=3,
        max_episode_steps=5
    )

    assert len(results) == 3

    assert all(
        row["episode_steps"] <= 5
        for row in results
    )


def test_evaluation_does_not_train():

    class EvaluationOnlyAgent:

        def select_action(self, state, epsilon=0.0):

            assert epsilon == 0.0
            return 0

        def update(self, *args):

            raise AssertionError(
                "Evaluation must not update the agent"
            )

    results = evaluate(
        EvaluationOnlyAgent(),
        episodes=2,
        max_episode_steps=5
    )

    assert len(results) == 2


def test_no_valid_laps():

    results = evaluate(
        RandomTestAgent(),
        episodes=2,
        max_episode_steps=5
    )

    summary = summarize_results(
        results,
        "Random baseline"
    )

    assert summary["valid_laps"] == 0
    assert summary["valid_lap_rate"] == 0
    assert summary["mean_valid_lap_time"] is None
    assert summary["best_valid_lap_time"] is None


def test_summary_calculations():

    results = [
        {
            "valid_lap": True,
            "lap_finished": True,
            "lap_time": 20.0,
            "off_track_events": 0,
            "crashed": False,
            "timed_out": False,
            "track_completion": 1.0,
            "total_reward": 90.0
        },
        {
            "valid_lap": True,
            "lap_finished": True,
            "lap_time": 30.0,
            "off_track_events": 0,
            "crashed": False,
            "timed_out": False,
            "track_completion": 1.0,
            "total_reward": 80.0
        },
        {
            "valid_lap": False,
            "lap_finished": False,
            "lap_time": None,
            "off_track_events": 1,
            "crashed": True,
            "timed_out": False,
            "track_completion": 0.2,
            "total_reward": -10.0
        }
    ]

    summary = summarize_results(
        results,
        "Test agent"
    )

    assert summary["valid_laps"] == 2

    assert summary["valid_lap_rate"] == pytest.approx(
        2 / 3
    )

    assert summary["mean_valid_lap_time"] == 25.0
    assert summary["best_valid_lap_time"] == 20.0

    assert summary["crash_rate"] == pytest.approx(
        1 / 3
    )

    assert summary["off_track_rate"] == pytest.approx(
        1 / 3
    )


def test_evaluation_csv_output(tmp_path):

    filepath = tmp_path / "evaluation.csv"

    evaluate(
        RandomTestAgent(),
        episodes=2,
        max_episode_steps=5,
        results_path=filepath
    )

    assert filepath.exists()
