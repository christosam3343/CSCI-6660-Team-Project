import numpy as np
import pytest

from agents.q_learning import (
    CompactQLearningAgent,
    discretize_state,
)

from agents.structured_exploration import (
    StructuredExploration,
)


def test_sustained_exploration():

    agent = CompactQLearningAgent(seed=123)

    wrapper = StructuredExploration(agent, block_steps=8)

    state = [0, 0, 0, 0, 0]

    for _ in range(20):

        actions = [wrapper.select_action(state, epsilon=1.0) for _ in range(8)]

        assert len(set(actions)) == 1

        assert 0 <= actions[0] < 5


def test_learning_delegation():

    agent = CompactQLearningAgent()

    wrapper = StructuredExploration(agent)

    state = [0, 0, 0, 0, 0]

    wrapper.update(state, 3, 1.0, state, terminated=False)

    index = discretize_state(state, agent.bin_edges)

    assert agent.q_table[index][3] == (pytest.approx(0.1))

    assert np.count_nonzero(agent.q_table) == 1


def test_greedy_evaluation():

    agent = CompactQLearningAgent()

    wrapper = StructuredExploration(agent)

    state = [0, 0, 0, 0, 0]

    index = discretize_state(state, agent.bin_edges)

    agent.q_table[index][3] = 5.0

    # Start an exploratory block
    wrapper.select_action(state, epsilon=1.0)

    # Evaluation must override exploration
    actions = [wrapper.select_action(state, epsilon=0.0) for _ in range(100)]

    assert actions == [3] * 100

    assert wrapper._remaining == 0


def test_terminal_reset():

    agent = CompactQLearningAgent()

    wrapper = StructuredExploration(agent)

    state = [0, 0, 0, 0, 0]

    action = wrapper.select_action(state, epsilon=1.0)

    assert wrapper._remaining == 7

    wrapper.update(state, action, -10.0, None, terminated=True)

    assert wrapper._remaining == 0
    assert wrapper._action is None
    assert wrapper._episode_steps == 0


def test_timeout_reset():

    agent = CompactQLearningAgent()

    wrapper = StructuredExploration(agent, block_steps=8, max_episode_steps=3)

    state = [0, 0, 0, 0, 0]

    for _ in range(3):

        action = wrapper.select_action(state, epsilon=1.0)

        wrapper.update(state, action, -0.01, state, terminated=False)

    assert wrapper._remaining == 0
    assert wrapper._action is None
    assert wrapper._episode_steps == 0


def test_exploration_reproducibility():

    agent_a = CompactQLearningAgent(seed=123)
    agent_b = CompactQLearningAgent(seed=123)

    wrapper_a = StructuredExploration(agent_a)
    wrapper_b = StructuredExploration(agent_b)

    state = [0, 0, 0, 0, 0]

    actions_a = [wrapper_a.select_action(state, epsilon=1.0) for _ in range(100)]

    actions_b = [wrapper_b.select_action(state, epsilon=1.0) for _ in range(100)]

    assert actions_a == actions_b


def test_invalid_block_steps():

    agent = CompactQLearningAgent()

    with pytest.raises(ValueError):

        StructuredExploration(agent, block_steps=0)
