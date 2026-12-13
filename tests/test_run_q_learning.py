"""Integration tests for the tabular Q-learning training CLI."""

import json
import sys

from types import SimpleNamespace

import numpy as np
import pytest

import run_q_learning

from agents.q_learning import (
    QLearningAgent,
    CompactQLearningAgent,
    DynamicsQLearningAgent,
    DYNAMICS_OFFSET_THRESHOLD,
)


@pytest.mark.parametrize(
    "mode,agent_class,expected_size",
    [
        ("original", QLearningAgent, 52920),
        ("compact", CompactQLearningAgent, 13125),
        ("dynamics", DynamicsQLearningAgent, 39690),
    ],
)
def test_training_cli_representation_and_metadata(
    tmp_path,
    monkeypatch,
    mode,
    agent_class,
    expected_size,
):

    monkeypatch.chdir(tmp_path)

    name = f"test_{mode}"

    # Avoid requiring a Git repository in the temporary directory.
    git_stub = SimpleNamespace(
        check_output=lambda command, **kwargs: (
            "test_commit\n" if command[1] == "rev-parse" else ""
        )
    )

    monkeypatch.setattr(run_q_learning, "subprocess", git_stub)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_q_learning.py",
            "--steps",
            "10",
            "--seed",
            "123",
            "--discretization",
            mode,
            "--name",
            name,
        ],
    )

    run_q_learning.main()

    model_path = tmp_path / "models" / f"{name}.npz"

    results_path = tmp_path / "results" / f"{name}_training.csv"

    config_path = tmp_path / "results" / f"{name}_config.json"

    assert model_path.is_file()
    assert results_path.is_file()
    assert config_path.is_file()

    metadata = json.loads(config_path.read_text(encoding="utf-8"))

    assert metadata["discretization"] == mode
    assert metadata["agent_class"] == agent_class.__name__
    assert metadata["training_steps"] == 10
    assert metadata["training_seed"] == 123
    assert metadata["track_seed"] == 42
    assert metadata["total_q_values"] == expected_size

    assert metadata["action_repeat"] == 1
    assert metadata["policy_decisions"] == 10
    assert metadata["reward_shaping"] is False

    assert metadata["git_commit"] == "test_commit"
    assert metadata["git_dirty"] is False

    assert len(metadata["state_features"]) == 5

    if mode == "dynamics":

        assert metadata["dynamics_enabled"] is True

        assert metadata["state_features"][4] == "signed_offset_change"

        config = metadata["dynamics_config"]

        assert config["representation_version"] == 1

        assert config["movement_threshold"] == DYNAMICS_OFFSET_THRESHOLD

        assert config["movement_interval_physics_steps"] == 1

        assert config["initial_offset_change"] == 0.0

        assert metadata["state_bin_counts"] == [6, 9, 7, 7, 3]

    else:

        assert metadata["dynamics_enabled"] is False
        assert metadata["dynamics_config"] is None

        assert metadata["state_features"][4] == "boundary_proximity"

    restored = agent_class()

    restored.load(model_path)

    assert restored.q_table.size == expected_size

    assert np.all(np.isfinite(restored.q_table))

    assert list(restored.q_table.shape) == metadata["q_table_shape"]

    assert np.count_nonzero(restored.q_table) == metadata["nonzero_q_values"]


def test_training_cli_rejects_invalid_discretization(
    tmp_path,
    monkeypatch,
):

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_q_learning.py",
            "--discretization",
            "invalid_representation",
        ],
    )

    with pytest.raises(SystemExit) as error:

        run_q_learning.main()

    assert error.value.code == 2

    assert not (tmp_path / "models").exists()
    assert not (tmp_path / "results").exists()


def test_training_cli_protects_existing_dynamics_model(
    tmp_path,
    monkeypatch,
):

    monkeypatch.chdir(tmp_path)

    models = tmp_path / "models"

    models.mkdir()

    existing = models / "protected_model.npz"

    original_content = b"existing model"

    existing.write_bytes(original_content)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_q_learning.py",
            "--steps",
            "10",
            "--discretization",
            "dynamics",
            "--name",
            "protected_model",
        ],
    )

    with pytest.raises(SystemExit) as error:

        run_q_learning.main()

    assert error.value.code == 2

    assert existing.read_bytes() == original_content
