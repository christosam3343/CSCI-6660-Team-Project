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


def test_block_update_discounted_rewards():

    agent = QLearningAgent(learning_rate=1.0, discount_factor=0.5)

    state = [0.10, 0, 0, 0, 0]

    index = discretize_state(state)

    agent.update_block(
        state=state, action=3, rewards=[1.0, 2.0, 4.0], next_state=None, terminated=True
    )

    # 1 + 0.5*2 + 0.25*4 = 3
    assert agent.q_table[index][3] == pytest.approx(3.0)


def test_block_update_bootstrapping():

    agent = QLearningAgent(learning_rate=1.0, discount_factor=0.5)

    state = [0.10, 0, 0, 0, 0]
    next_state = [0.30, 0, 0, 0, 0]

    index = discretize_state(state)
    next_index = discretize_state(next_state)

    agent.q_table[next_index][2] = 8.0

    agent.update_block(
        state=state,
        action=3,
        rewards=[1.0, 2.0, 4.0],
        next_state=next_state,
        terminated=False,
    )

    # Discounted rewards = 3
    # Bootstrap = 0.5**3 * 8 = 1
    # Target = 4
    assert agent.q_table[index][3] == pytest.approx(4.0)


def test_block_update_terminal_transition():

    agent = QLearningAgent(learning_rate=1.0, discount_factor=0.5)

    state = [0.10, 0, 0, 0, 0]
    next_state = [0.30, 0, 0, 0, 0]

    index = discretize_state(state)
    next_index = discretize_state(next_state)

    agent.q_table[next_index][2] = 100.0

    agent.update_block(
        state=state,
        action=4,
        rewards=[1.0, -10.0],
        next_state=next_state,
        terminated=True,
    )

    # 1 + 0.5*(-10) = -4
    # Terminal transition ignores the next Q-value
    assert agent.q_table[index][4] == pytest.approx(-4.0)


def test_block_update_learning_rate():

    agent = QLearningAgent(learning_rate=0.1, discount_factor=0.5)

    state = [0.10, 0, 0, 0, 0]

    index = discretize_state(state)

    agent.q_table[index][3] = 2.0

    agent.update_block(
        state=state, action=3, rewards=[1.0, 2.0, 4.0], next_state=None, terminated=True
    )

    # Target = 3
    # Updated Q = 2 + 0.1*(3 - 2)
    assert agent.q_table[index][3] == pytest.approx(2.1)


def test_block_update_single_step_equivalence():

    agent = QLearningAgent(learning_rate=0.1, discount_factor=0.99)

    state = [0.22, 0, 0, 0, 0]
    next_state = [0.30, 0, 0, 0, 0]

    index = discretize_state(state)
    next_index = discretize_state(next_state)

    agent.q_table[index][3] = 2.0
    agent.q_table[next_index][1] = 4.0

    agent.update_block(
        state=state, action=3, rewards=[0.5], next_state=next_state, terminated=False
    )

    assert agent.q_table[index][3] == pytest.approx(2.246)


def test_block_update_ten_steps():

    agent = QLearningAgent(learning_rate=1.0, discount_factor=0.99)

    state = [0.10, 0, 0, 0, 0]
    next_state = [0.30, 0, 0, 0, 0]

    index = discretize_state(state)
    next_index = discretize_state(next_state)

    agent.q_table[next_index][1] = 5.0

    agent.update_block(
        state=state,
        action=2,
        rewards=[-0.01] * 10,
        next_state=next_state,
        terminated=False,
    )

    expected_reward = -0.01 * (1 - 0.99**10) / (1 - 0.99)

    expected_target = expected_reward + 0.99**10 * 5.0

    assert agent.q_table[index][2] == pytest.approx(expected_target)


def test_block_update_empty_rewards():

    agent = QLearningAgent()

    state = [0, 0, 0, 0, 0]

    with pytest.raises(ValueError):

        agent.update_block(
            state=state, action=3, rewards=[], next_state=state, terminated=False
        )


@pytest.mark.parametrize("invalid_reward", [np.nan, np.inf, -np.inf])
def test_block_update_invalid_rewards(invalid_reward):

    agent = QLearningAgent()

    state = [0, 0, 0, 0, 0]

    with pytest.raises(ValueError):

        agent.update_block(
            state=state,
            action=3,
            rewards=[1.0, invalid_reward],
            next_state=state,
            terminated=False,
        )

    assert np.count_nonzero(agent.q_table) == 0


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


def test_default_action_repeat():

    agent = QLearningAgent()

    assert agent.action_repeat == 1


def test_action_repeat_model_persistence(tmp_path):

    original = QLearningAgent(action_repeat=10)

    original.q_table.flat[0] = 3.25

    model_path = tmp_path / "temporal_model.npz"

    original.save(model_path)

    with np.load(model_path, allow_pickle=False) as model:

        assert "action_repeat" in model.files

        assert model["action_repeat"].shape == ()

        assert model["action_repeat"].item() == 10

    restored = QLearningAgent()

    restored.load(model_path)

    assert restored.action_repeat == 10

    np.testing.assert_array_equal(original.q_table, restored.q_table)


def test_legacy_model_action_repeat(tmp_path):

    original = QLearningAgent()

    original.q_table.flat[0] = 1.25

    model_path = tmp_path / "legacy_model.npz"

    # Reproduce the previous model format
    np.savez_compressed(
        model_path,
        q_table=original.q_table,
        bin_counts=np.asarray(original.bin_counts),
        bin_edges=np.concatenate(original.bin_edges),
    )

    restored = QLearningAgent(action_repeat=10)

    restored.load(model_path)

    # Legacy models always used single-step evaluation
    assert restored.action_repeat == 1

    np.testing.assert_array_equal(original.q_table, restored.q_table)


@pytest.mark.parametrize("invalid_repeat", [0, -1, 2.5, True])
def test_invalid_agent_action_repeat(invalid_repeat):

    with pytest.raises(ValueError):

        QLearningAgent(action_repeat=invalid_repeat)


@pytest.mark.parametrize(
    "invalid_metadata",
    [
        np.asarray(0),
        np.asarray(-5),
        np.asarray(2.5),
        np.asarray(True),
        np.asarray([10]),
    ],
)
def test_invalid_saved_action_repeat(
    tmp_path,
    invalid_metadata,
):

    agent = QLearningAgent(action_repeat=5)

    agent.q_table.flat[0] = 7.0

    original_table = agent.q_table.copy()

    model_path = tmp_path / "invalid_repeat.npz"

    np.savez_compressed(
        model_path,
        q_table=np.zeros_like(agent.q_table),
        bin_counts=np.asarray(agent.bin_counts),
        bin_edges=np.concatenate(agent.bin_edges),
        action_repeat=invalid_metadata,
    )

    with pytest.raises(ValueError):

        agent.load(model_path)

    # A failed load must preserve the existing agent
    assert agent.action_repeat == 5

    np.testing.assert_array_equal(agent.q_table, original_table)
