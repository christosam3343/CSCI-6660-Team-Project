import csv
import pytest

from config import EPSILON_START, EPSILON_END
from train import get_epsilon, train, RandomTestAgent


def test_epsilon_start():

    assert get_epsilon(0, 1000) == pytest.approx(
        EPSILON_START
    )


def test_epsilon_end():

    assert get_epsilon(1000, 1000) == pytest.approx(
        EPSILON_END
    )


def test_epsilon_decreases():

    assert get_epsilon(100, 1000) > get_epsilon(
        500, 1000
    )


def test_training_step_budget():

    agent = RandomTestAgent()

    results = train(
        agent,
        total_steps=7,
        max_episode_steps=3
    )

    assert results[-1]["global_step"] == 7

    assert sum(
        row["episode_steps"] for row in results
    ) == 7

    assert len(results) == 3

    assert results[-1]["episode_complete"] is False


def test_training_csv_output(tmp_path):

    agent = RandomTestAgent()

    filepath = tmp_path / "training.csv"

    train(
        agent,
        total_steps=10,
        max_episode_steps=5,
        results_path=filepath
    )

    assert filepath.exists()

    with filepath.open(newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert int(rows[-1]["global_step"]) == 10
    assert "total_reward" in rows[0]
    assert "valid_lap" in rows[0]
