import csv

import numpy as np
import pytest

from config import EPSILON_START, EPSILON_END
from train import get_epsilon, train, RandomTestAgent
from agents.q_learning import DynamicsQLearningAgent


def test_epsilon_start():

    assert get_epsilon(0, 1000) == pytest.approx(EPSILON_START)


def test_epsilon_end():

    assert get_epsilon(1000, 1000) == pytest.approx(EPSILON_END)


def test_epsilon_decreases():

    assert get_epsilon(100, 1000) > get_epsilon(500, 1000)


def test_training_step_budget():

    agent = RandomTestAgent()

    results = train(agent, total_steps=7, max_episode_steps=3)

    assert results[-1]["global_step"] == 7

    assert sum(row["episode_steps"] for row in results) == 7

    assert len(results) == 3

    assert results[-1]["episode_complete"] is False


def test_training_csv_output(tmp_path):

    agent = RandomTestAgent()

    filepath = tmp_path / "training.csv"

    train(agent, total_steps=10, max_episode_steps=5, results_path=filepath)

    assert filepath.exists()

    with filepath.open(newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert int(rows[-1]["global_step"]) == 10
    assert "total_reward" in rows[0]
    assert "valid_lap" in rows[0]


class RecordingBlockAgent:
    """Record decisions and updates for training-loop tests."""

    def __init__(self):

        self.decisions = []
        self.blocks = []

    def select_action(self, state, epsilon=0.0):

        self.decisions.append(epsilon)

        return 0

    def update(self, *args):

        raise AssertionError("Repeated actions must use update_block()")

    def update_block(
        self,
        state,
        action,
        rewards,
        next_state,
        terminated,
    ):

        self.blocks.append(
            {
                "action": action,
                "rewards": list(rewards),
                "terminated": terminated,
            }
        )


def test_action_repeat_step_budget():

    agent = RecordingBlockAgent()

    results = train(agent, total_steps=23, max_episode_steps=100, action_repeat=10)

    assert results[-1]["global_step"] == 23

    assert len(agent.decisions) == 3
    assert len(agent.blocks) == 3

    assert [len(block["rewards"]) for block in agent.blocks] == [10, 10, 3]

    assert results[-1]["episode_complete"] is False


def test_action_repeat_episode_boundary():

    agent = RecordingBlockAgent()

    results = train(agent, total_steps=15, max_episode_steps=7, action_repeat=5)

    assert len(results) == 3

    assert [row["episode_steps"] for row in results] == [7, 7, 1]

    assert [len(block["rewards"]) for block in agent.blocks] == [5, 2, 5, 2, 1]

    assert results[0]["timed_out"] is True
    assert results[1]["timed_out"] is True

    assert results[2]["episode_complete"] is False

    # Time limits must preserve bootstrapping
    assert all(not block["terminated"] for block in agent.blocks)


def test_action_repeat_epsilon_schedule():

    agent = RecordingBlockAgent()

    train(agent, total_steps=25, max_episode_steps=100, action_repeat=10)

    assert agent.decisions == pytest.approx(
        [get_epsilon(0, 25), get_epsilon(10, 25), get_epsilon(20, 25)]
    )


def test_action_repeat_reward_accounting():

    agent = RecordingBlockAgent()

    results = train(agent, total_steps=20, max_episode_steps=100, action_repeat=5)

    recorded_rewards = [reward for block in agent.blocks for reward in block["rewards"]]

    assert len(recorded_rewards) == 20

    assert sum(recorded_rewards) == pytest.approx(results[0]["total_reward"])

    assert results[0]["training_total_reward"] == (
        pytest.approx(results[0]["total_reward"])
    )


def test_action_repeat_reward_shaping():

    agent = RecordingBlockAgent()

    results = train(
        agent,
        total_steps=30,
        max_episode_steps=100,
        action_repeat=10,
        reward_shaping=True,
    )

    recorded_rewards = [reward for block in agent.blocks for reward in block["rewards"]]

    assert len(recorded_rewards) == 30

    assert results[0]["shaping_total"] < 0

    # Stationary penalty starts on physics step 25
    assert recorded_rewards[24] < recorded_rewards[23]

    assert sum(recorded_rewards) == pytest.approx(results[0]["training_total_reward"])


@pytest.mark.parametrize("invalid_repeat", [0, -1, 2.5, True])
def test_invalid_action_repeat(invalid_repeat):

    agent = RecordingBlockAgent()

    with pytest.raises(ValueError):

        train(agent, total_steps=10, action_repeat=invalid_repeat)


def test_action_repeat_incompatible_agent():

    agent = RandomTestAgent()

    with pytest.raises(ValueError, match="update_block"):

        train(agent, total_steps=10, action_repeat=5)


@pytest.mark.parametrize(
    "agent_repeat, training_repeat",
    [
        (10, 1),
        (1, 10),
        (5, 10),
    ],
)
def test_training_action_repeat_mismatch(
    agent_repeat,
    training_repeat,
):

    from agents.q_learning import QLearningAgent

    agent = QLearningAgent(action_repeat=agent_repeat)

    with pytest.raises(ValueError, match="does not match"):

        train(agent, total_steps=10, action_repeat=training_repeat)


class RecordingDynamicsAgent(DynamicsQLearningAgent):
    """Record transformed observations during training."""

    def __init__(self, action_repeat=1):

        super().__init__(action_repeat=action_repeat)

        self.transformations = []
        self.decisions = []
        self.transitions = []

    def transform_state(self, state, previous_state=None):

        transformed = super().transform_state(state, previous_state)

        self.transformations.append(
            {
                "raw": state.copy(),
                "previous": (None if previous_state is None else previous_state.copy()),
                "transformed": transformed.copy(),
            }
        )

        return transformed

    def select_action(self, state, epsilon=0.0):

        self.decisions.append(state.copy())

        # Deterministic acceleration for observation tests
        return 3

    def update(self, state, action, reward, next_state, terminated):

        self.transitions.append((state.copy(), next_state.copy()))

    def update_block(
        self,
        state,
        action,
        rewards,
        next_state,
        terminated,
    ):

        self.transitions.append((state.copy(), next_state.copy()))


def test_training_transforms_dynamics_observations():

    agent = RecordingDynamicsAgent()

    train(agent, total_steps=10, max_episode_steps=100)

    # One reset plus ten physics observations
    assert len(agent.transformations) == 11

    assert len(agent.decisions) == 10
    assert len(agent.transitions) == 10

    assert agent.transformations[0]["previous"] is None
    assert agent.decisions[0][4] == 0.0

    for i in range(10):

        current = agent.transformations[i]
        following = agent.transformations[i + 1]

        np.testing.assert_array_equal(following["previous"], current["raw"])

        expected_delta = float(following["raw"][2]) - float(current["raw"][2])

        assert following["transformed"][4] == pytest.approx(expected_delta)

        np.testing.assert_array_equal(agent.decisions[i], current["transformed"])

        state, next_state = agent.transitions[i]

        np.testing.assert_array_equal(state, current["transformed"])

        np.testing.assert_array_equal(next_state, following["transformed"])


def test_training_resets_dynamics_history():

    agent = RecordingDynamicsAgent()

    train(agent, total_steps=9, max_episode_steps=3)

    resets = [record for record in agent.transformations if record["previous"] is None]

    assert len(resets) == 3

    assert len(agent.transformations) == 12

    for record in resets:

        assert record["transformed"][4] == 0.0

    for index in (0, 3, 6):

        assert agent.decisions[index][4] == 0.0


def test_dynamics_history_uses_consecutive_physics_steps():

    agent = RecordingDynamicsAgent(action_repeat=5)

    train(agent, total_steps=12, max_episode_steps=100, action_repeat=5)

    assert len(agent.transformations) == 13
    assert len(agent.decisions) == 3
    assert len(agent.transitions) == 3

    for i in range(1, 13):

        current = agent.transformations[i]
        previous = agent.transformations[i - 1]

        np.testing.assert_array_equal(current["previous"], previous["raw"])

    expected_boundaries = [
        (0, 5),
        (5, 10),
        (10, 12),
    ]

    for transition, boundaries in zip(agent.transitions, expected_boundaries):

        state, next_state = transition
        start, end = boundaries

        np.testing.assert_array_equal(
            state, agent.transformations[start]["transformed"]
        )

        np.testing.assert_array_equal(
            next_state, agent.transformations[end]["transformed"]
        )


def test_dynamics_training_preserves_raw_shaping_observations(
    monkeypatch,
):

    observations = []

    class RecordingShaper:

        def reset(self):
            pass

        def adjustment(self, state):

            observations.append(state.copy())

            return 0.0

    monkeypatch.setattr("train.RewardShaper", RecordingShaper)

    agent = RecordingDynamicsAgent()

    train(agent, total_steps=10, max_episode_steps=100, reward_shaping=True)

    assert len(observations) == 10

    for i, observation in enumerate(observations):

        np.testing.assert_array_equal(observation, agent.transformations[i + 1]["raw"])


def test_training_rejects_invalid_transform_method():

    agent = RandomTestAgent()

    agent.transform_state = 123

    with pytest.raises(TypeError, match="transform_state"):

        train(agent, total_steps=5)
