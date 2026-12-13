import numpy as np
import pytest

from agents.q_learning import (
    QLearningAgent,
    CompactQLearningAgent,
    discretize_state,
    COMPACT_BIN_COUNTS,
)


def test_compact_state_representation():

    agent = CompactQLearningAgent()

    assert COMPACT_BIN_COUNTS == (5, 7, 5, 5, 3)

    assert agent.q_table.shape == (5, 7, 5, 5, 3, 5)

    assert agent.q_table.size == 13125

    stationary = [0, 0, 0, 0, 0]
    moving = [0.02, 0, 0, 0, 0]

    assert discretize_state(stationary, agent.bin_edges) == (0, 3, 2, 2, 0)

    assert discretize_state(moving, agent.bin_edges) == (1, 3, 2, 2, 0)


def test_compact_learning_update():

    agent = CompactQLearningAgent()

    state = [0, 0, 0, 0, 0]

    index = discretize_state(state, agent.bin_edges)

    agent.update(state, 3, 1.0, state, terminated=False)

    assert agent.q_table[index][3] == pytest.approx(0.1)

    assert np.count_nonzero(agent.q_table) == 1

    assert agent.select_action(state, epsilon=0.0) == 3


def test_compact_bootstrapping():

    agent = CompactQLearningAgent()

    state = [0.22, 0, 0, 0, 0]
    next_state = [0.30, 0, 0, 0, 0]

    current_index = discretize_state(state, agent.bin_edges)

    next_index = discretize_state(next_state, agent.bin_edges)

    agent.q_table[current_index][3] = 2.0
    agent.q_table[next_index][1] = 4.0

    agent.update(state, 3, 0.5, next_state, terminated=False)

    assert agent.q_table[current_index][3] == (pytest.approx(2.246))


def test_compact_terminal_update():

    agent = CompactQLearningAgent()

    state = [0, 0, 0, 0, 0]

    index = discretize_state(state, agent.bin_edges)

    agent.q_table[index][3] = 2.0

    agent.update(state, 3, 0.5, None, terminated=True)

    assert agent.q_table[index][3] == (pytest.approx(1.85))


def test_compact_model_save_and_load(tmp_path):

    original = CompactQLearningAgent()

    original.q_table[:] = original.rng.normal(size=original.q_table.shape)

    model_path = tmp_path / "compact_model.npz"

    original.save(model_path)

    restored = CompactQLearningAgent()
    restored.load(model_path)

    np.testing.assert_array_equal(original.q_table, restored.q_table)


@pytest.mark.parametrize(
    "source_class, target_class",
    [
        (QLearningAgent, CompactQLearningAgent),
        (CompactQLearningAgent, QLearningAgent),
    ],
)
def test_incompatible_agent_models(tmp_path, source_class, target_class):

    source = source_class()
    target = target_class()

    model_path = tmp_path / "model.npz"

    source.save(model_path)

    with pytest.raises(ValueError):
        target.load(model_path)
