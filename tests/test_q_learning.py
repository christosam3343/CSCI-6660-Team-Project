import numpy as np
import pytest

from config import NUM_ACTIONS

from agents.q_learning import (
    QLearningAgent,
    discretize_state,
    STATE_BIN_EDGES,
    STATE_BIN_COUNTS,
)


def test_q_table_shape():

    agent = QLearningAgent()

    assert STATE_BIN_COUNTS == (6, 9, 7, 7, 4)

    assert agent.q_table.shape == (6, 9, 7, 7, 4, 5)

    assert agent.q_table.size == 52920


def test_q_table_zero_initialization():

    agent = QLearningAgent()

    assert np.all(agent.q_table == 0.0)


@pytest.mark.parametrize(
    "state, expected",
    [
        ([0, 0, 0, 0, 0], (0, 4, 3, 3, 0)),
        ([0.42, -0.12, 0.24, 0.36, 0.24], (4, 1, 4, 5, 1)),
        ([1, 1, 1, 1, 1], (5, 8, 6, 6, 3)),
    ],
)
def test_discretize_state(state, expected):

    assert discretize_state(state) == expected


@pytest.mark.parametrize(
    "state",
    [
        [0, 0, 0],
        [np.nan, 0, 0, 0, 0],
        [np.inf, 0, 0, 0, 0],
    ],
)
def test_invalid_state(state):

    with pytest.raises(ValueError):

        discretize_state(state)


def test_greedy_action_selection():

    agent = QLearningAgent()

    state = [0, 0, 0, 0, 0]

    discrete_state = discretize_state(state)

    agent.q_table[discrete_state][3] = 5.0

    action = agent.select_action(state, epsilon=0.0)

    assert action == 3


def test_deterministic_evaluation():

    agent = QLearningAgent()

    state = [0, 0, 0, 0, 0]

    actions = [agent.select_action(state, epsilon=0.0) for _ in range(100)]

    assert actions == [0] * 100


def test_random_exploration():

    agent = QLearningAgent()

    state = [0, 0, 0, 0, 0]

    actions = [agent.select_action(state, epsilon=1.0) for _ in range(200)]

    assert set(actions) == set(range(NUM_ACTIONS))


def test_exploration_reproducibility():

    agent_a = QLearningAgent(seed=123)

    agent_b = QLearningAgent(seed=123)

    state = [0, 0, 0, 0, 0]

    actions_a = [agent_a.select_action(state, epsilon=1.0) for _ in range(100)]

    actions_b = [agent_b.select_action(state, epsilon=1.0) for _ in range(100)]

    assert actions_a == actions_b


@pytest.mark.parametrize(
    "action, reward, expected",
    [
        (3, 1.0, 0.1),
        (4, -2.0, -0.2),
    ],
)
def test_reward_update(action, reward, expected):

    agent = QLearningAgent()

    state = [0, 0, 0, 0, 0]

    agent.update(state, action, reward, state, terminated=False)

    q_values = agent.q_table[discretize_state(state)]

    assert q_values[action] == pytest.approx(expected)

    # Only the selected action should change
    assert np.count_nonzero(agent.q_table) == 1


def test_q_learning_bootstrapping():

    agent = QLearningAgent()

    state = [0.22, 0, 0, 0, 0]

    next_state = [0.30, 0, 0, 0, 0]

    current_index = discretize_state(state)

    next_index = discretize_state(next_state)

    agent.q_table[current_index][3] = 2.0

    agent.q_table[next_index][1] = 4.0

    agent.update(state, 3, 0.5, next_state, terminated=False)

    assert agent.q_table[current_index][3] == (pytest.approx(2.246))


def test_terminal_state_update():

    agent = QLearningAgent()

    state = [0.22, 0, 0, 0, 0]

    next_state = [0.30, 0, 0, 0, 0]

    current_index = discretize_state(state)

    next_index = discretize_state(next_state)

    agent.q_table[current_index][3] = 2.0

    agent.q_table[next_index][1] = 4.0

    agent.update(state, 3, 0.5, next_state, terminated=True)

    assert agent.q_table[current_index][3] == (pytest.approx(1.85))


def test_model_save_and_load(tmp_path):

    original_agent = QLearningAgent()

    original_agent.q_table[:] = original_agent.rng.normal(
        size=original_agent.q_table.shape
    )

    model_path = tmp_path / "q_learning.npz"

    original_agent.save(model_path)

    assert model_path.exists()

    restored_agent = QLearningAgent()

    restored_agent.load(model_path)

    np.testing.assert_array_equal(original_agent.q_table, restored_agent.q_table)

    state = [0.42, -0.12, 0.24, 0.36, 0.24]

    assert original_agent.select_action(
        state, epsilon=0.0
    ) == restored_agent.select_action(state, epsilon=0.0)


@pytest.mark.parametrize(
    "problem",
    [
        "invalid_shape",
        "invalid_boundaries",
        "non_finite_values",
    ],
)
def test_invalid_model_rejected(tmp_path, problem):

    agent = QLearningAgent()

    q_table = agent.q_table.copy()

    bin_counts = np.asarray(STATE_BIN_COUNTS)

    bin_edges = np.concatenate(STATE_BIN_EDGES)

    if problem == "invalid_shape":

        q_table = np.zeros((2, 5))

    elif problem == "invalid_boundaries":

        bin_edges[0] += 0.001

    elif problem == "non_finite_values":

        q_table.flat[0] = np.nan

    model_path = tmp_path / "invalid_model.npz"

    np.savez_compressed(
        model_path, q_table=q_table, bin_counts=bin_counts, bin_edges=bin_edges
    )

    with pytest.raises(ValueError):

        agent.load(model_path)
