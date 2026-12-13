"""Unit tests for dynamics-aware observation transformations."""

import numpy as np
import pytest

from agents.dynamics_features import build_dynamics_state

from agents.q_learning import (
    QLearningAgent,
    DynamicsQLearningAgent,
    STATE_BIN_EDGES,
    DYNAMICS_BIN_EDGES,
    DYNAMICS_BIN_COUNTS,
    DYNAMICS_OFFSET_THRESHOLD,
    discretize_state,
)


def test_reset_initializes_zero_offset_change():

    state = np.array([0.25, 0.12, 0.45, 0.10, 0.45])

    result = build_dynamics_state(state)

    assert result.shape == (5,)
    assert result[4] == 0.0

    np.testing.assert_array_equal(result[:4], state[:4])


@pytest.mark.parametrize(
    "previous_offset,current_offset,expected_change",
    [
        (0.60, 0.45, -0.15),
        (0.45, 0.60, 0.15),
        (0.40, 0.40, 0.00),
        (-1.00, 1.00, 2.00),
        (1.00, -1.00, -2.00),
    ],
)
def test_signed_offset_change(previous_offset, current_offset, expected_change):

    previous = np.array([0.25, 0.12, previous_offset, 0.10, abs(previous_offset)])

    current = np.array([0.25, 0.12, current_offset, 0.10, abs(current_offset)])

    result = build_dynamics_state(current, previous)

    assert result[4] == pytest.approx(expected_change)

    np.testing.assert_array_equal(result[:4], current[:4])


def test_input_observations_are_preserved():

    previous = np.array([0.20, 0.10, 0.60, 0.05, 0.60])

    current = np.array([0.25, 0.12, 0.45, 0.10, 0.45])

    previous_copy = previous.copy()
    current_copy = current.copy()

    result = build_dynamics_state(current, previous)

    assert not np.shares_memory(result, current)
    assert not np.shares_memory(result, previous)

    result[:] = 0.0

    np.testing.assert_array_equal(current, current_copy)
    np.testing.assert_array_equal(previous, previous_copy)


@pytest.mark.parametrize(
    "invalid_state",
    [
        np.zeros(4),
        np.zeros(6),
        np.zeros((1, 5)),
        np.zeros((5, 1)),
    ],
)
def test_invalid_observation_dimensions(invalid_state):

    valid = np.zeros(5)

    with pytest.raises(ValueError):
        build_dynamics_state(invalid_state)

    with pytest.raises(ValueError):
        build_dynamics_state(valid, invalid_state)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_current_observation(invalid_value):

    state = np.zeros(5)

    state[2] = invalid_value

    with pytest.raises(ValueError):
        build_dynamics_state(state)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_previous_observation(invalid_value):

    current = np.zeros(5)
    previous = np.zeros(5)

    previous[2] = invalid_value

    with pytest.raises(ValueError):
        build_dynamics_state(current, previous)


def test_float32_environment_observations():

    previous = np.array([0.25, 0.12, 0.60, 0.10, 0.60], dtype=np.float32)

    current = np.array([0.25, 0.12, 0.45, 0.10, 0.45], dtype=np.float32)

    result = build_dynamics_state(current, previous)

    assert result.dtype == np.float64
    assert result[4] == pytest.approx(-0.15)
    assert np.all(np.isfinite(result))


def test_opposite_movement_distinguishes_identical_states():

    current = np.array([0.25, 0.12, 0.45, 0.10, 0.45])

    previous_left = np.array([0.25, 0.12, 0.60, 0.10, 0.60])

    previous_right = np.array([0.25, 0.12, 0.30, 0.10, 0.30])

    leftward = build_dynamics_state(current, previous_left)

    rightward = build_dynamics_state(current, previous_right)

    np.testing.assert_array_equal(leftward[:4], rightward[:4])

    assert leftward[4] < 0
    assert rightward[4] > 0

    assert not np.array_equal(leftward, rightward)


def test_reset_discards_previous_movement():

    previous = np.array([0.25, 0.12, 0.60, 0.10, 0.60])
    current = np.array([0.25, 0.12, 0.45, 0.10, 0.45])

    moving = build_dynamics_state(current, previous)

    reset = build_dynamics_state(current)

    assert moving[4] == pytest.approx(-0.15)
    assert reset[4] == 0.0


def test_dynamics_q_table_shape():

    agent = DynamicsQLearningAgent()

    assert DYNAMICS_OFFSET_THRESHOLD == 0.001

    assert DYNAMICS_BIN_EDGES[:4] == STATE_BIN_EDGES[:4]

    assert DYNAMICS_BIN_COUNTS == (6, 9, 7, 7, 3)

    assert agent.q_table.shape == (6, 9, 7, 7, 3, 5)

    assert agent.q_table.size == 39690

    assert np.all(agent.q_table == 0.0)


@pytest.mark.parametrize(
    "movement,expected_bin",
    [
        (-0.010, 0),
        (-0.001, 1),
        (0.000, 1),
        (0.001, 2),
        (0.010, 2),
    ],
)
def test_dynamics_movement_discretization(movement, expected_bin):

    state = np.array([0.25, 0.10, 0.30, 0.00, movement])

    bins = discretize_state(state, DYNAMICS_BIN_EDGES)

    assert bins[4] == expected_bin


def test_dynamics_agent_distinguishes_lateral_direction():

    agent = DynamicsQLearningAgent()

    current = np.array([0.25, 0.10, 0.30, 0.00, 0.30])

    previous_left = np.array([0.25, 0.10, 0.35, 0.00, 0.35])

    previous_right = np.array([0.25, 0.10, 0.25, 0.00, 0.25])

    left_state = agent.transform_state(current, previous_left)

    right_state = agent.transform_state(current, previous_right)

    stable_state = agent.transform_state(current, current)

    left_bins = discretize_state(left_state, agent.bin_edges)

    right_bins = discretize_state(right_state, agent.bin_edges)

    stable_bins = discretize_state(stable_state, agent.bin_edges)

    assert left_bins[:4] == right_bins[:4]
    assert left_bins[:4] == stable_bins[:4]

    assert left_bins[4] == 0
    assert stable_bins[4] == 1
    assert right_bins[4] == 2


def test_dynamics_agent_model_round_trip(tmp_path):

    agent = DynamicsQLearningAgent()

    agent.q_table[1, 2, 3, 4, 1, 2] = 3.75

    path = tmp_path / "dynamics_model.npz"

    agent.save(path)

    restored = DynamicsQLearningAgent()

    restored.load(path)

    np.testing.assert_array_equal(restored.q_table, agent.q_table)

    assert restored.bin_edges == DYNAMICS_BIN_EDGES

    assert restored.action_repeat == 1


def test_dynamics_agent_rejects_original_model(tmp_path):

    original = QLearningAgent()

    path = tmp_path / "original_model.npz"

    original.save(path)

    dynamics = DynamicsQLearningAgent()

    with pytest.raises(ValueError):

        dynamics.load(path)


def test_original_agent_rejects_dynamics_model(tmp_path):

    dynamics = DynamicsQLearningAgent()

    path = tmp_path / "dynamics_model.npz"

    dynamics.save(path)

    original = QLearningAgent()

    with pytest.raises(ValueError):

        original.load(path)
