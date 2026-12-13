import numpy as np
import pytest

from agents.q_learning import DynamicsQLearningAgent
from evaluate import evaluate, summarize_results
from train import RandomTestAgent


def test_evaluation_episode_count():

    agent = RandomTestAgent()

    results = evaluate(agent, episodes=3, max_episode_steps=5)

    assert len(results) == 3

    assert all(row["episode_steps"] <= 5 for row in results)


def test_evaluation_does_not_train():

    class EvaluationOnlyAgent:

        def select_action(self, state, epsilon=0.0):

            assert epsilon == 0.0
            return 0

        def update(self, *args):

            raise AssertionError("Evaluation must not update the agent")

    results = evaluate(EvaluationOnlyAgent(), episodes=2, max_episode_steps=5)

    assert len(results) == 2


def test_no_valid_laps():

    results = evaluate(RandomTestAgent(), episodes=2, max_episode_steps=5)

    summary = summarize_results(results, "Random baseline")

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
            "total_reward": 90.0,
        },
        {
            "valid_lap": True,
            "lap_finished": True,
            "lap_time": 30.0,
            "off_track_events": 0,
            "crashed": False,
            "timed_out": False,
            "track_completion": 1.0,
            "total_reward": 80.0,
        },
        {
            "valid_lap": False,
            "lap_finished": False,
            "lap_time": None,
            "off_track_events": 1,
            "crashed": True,
            "timed_out": False,
            "track_completion": 0.2,
            "total_reward": -10.0,
        },
    ]

    summary = summarize_results(results, "Test agent")

    assert summary["valid_laps"] == 2

    assert summary["valid_lap_rate"] == pytest.approx(2 / 3)

    assert summary["mean_valid_lap_time"] == 25.0
    assert summary["best_valid_lap_time"] == 20.0

    assert summary["crash_rate"] == pytest.approx(1 / 3)

    assert summary["off_track_rate"] == pytest.approx(1 / 3)


def test_evaluation_csv_output(tmp_path):

    filepath = tmp_path / "evaluation.csv"

    evaluate(RandomTestAgent(), episodes=2, max_episode_steps=5, results_path=filepath)

    assert filepath.exists()


class RecordingEvaluationAgent:
    """Record decisions made during frozen evaluation."""

    def __init__(self):

        self.decisions = []

    def select_action(self, state, epsilon=0.0):

        self.decisions.append(epsilon)

        return 0

    def update(self, *args, **kwargs):

        raise AssertionError("Evaluation must never call update()")

    def update_block(self, *args, **kwargs):

        raise AssertionError("Evaluation must never call update_block()")


def test_evaluation_action_repeat():

    agent = RecordingEvaluationAgent()

    results = evaluate(agent, episodes=1, max_episode_steps=23, action_repeat=10)

    # Decision blocks should contain 10, 10 and 3 steps
    assert len(agent.decisions) == 3

    assert results[0]["episode_steps"] == 23

    assert results[0]["timed_out"] is True

    assert all(epsilon == 0.0 for epsilon in agent.decisions)


def test_evaluation_action_repeat_episode_reset():

    agent = RecordingEvaluationAgent()

    results = evaluate(agent, episodes=3, max_episode_steps=7, action_repeat=5)

    # Each episode requires two decisions
    assert len(agent.decisions) == 6

    assert len(results) == 3

    assert all(row["episode_steps"] == 7 for row in results)

    assert all(row["timed_out"] for row in results)


def test_evaluation_default_action_repeat():

    agent = RecordingEvaluationAgent()

    results = evaluate(agent, episodes=1, max_episode_steps=12)

    # Default behavior selects one action per physics step
    assert len(agent.decisions) == 12

    assert results[0]["episode_steps"] == 12


def test_evaluation_action_repeat_reward_consistency():

    original_agent = RecordingEvaluationAgent()

    repeated_agent = RecordingEvaluationAgent()

    original = evaluate(
        original_agent, episodes=1, max_episode_steps=30, action_repeat=1
    )

    repeated = evaluate(
        repeated_agent, episodes=1, max_episode_steps=30, action_repeat=10
    )

    # Both agents always select idle
    assert repeated[0]["total_reward"] == pytest.approx(original[0]["total_reward"])

    assert repeated[0]["track_completion"] == pytest.approx(
        original[0]["track_completion"]
    )

    assert repeated[0]["elapsed_time"] == pytest.approx(original[0]["elapsed_time"])

    assert len(original_agent.decisions) == 30

    assert len(repeated_agent.decisions) == 3


def test_evaluation_repeats_selected_action(monkeypatch):

    from environment.racing_env import RacingEnv

    executed_actions = []

    original_step = RacingEnv.step

    def recording_step(self, action):

        executed_actions.append(action)

        return original_step(self, action)

    monkeypatch.setattr(RacingEnv, "step", recording_step)

    class AlternatingAgent:

        def __init__(self):

            self.actions = iter([3, 2, 4])

        def select_action(self, state, epsilon=0.0):

            assert epsilon == 0.0

            return next(self.actions)

    agent = AlternatingAgent()

    evaluate(agent, episodes=1, max_episode_steps=12, action_repeat=5)

    assert executed_actions == ([3] * 5 + [2] * 5 + [4] * 2)


def test_evaluation_action_repeat_early_crash():

    class AcceleratingAgent:

        def select_action(self, state, epsilon=0.0):

            return 3

    results = evaluate(
        AcceleratingAgent(), episodes=1, max_episode_steps=3000, action_repeat=3000
    )

    # Accelerating continuously must terminate early
    assert results[0]["crashed"] is True

    assert results[0]["episode_steps"] < 3000

    assert results[0]["timed_out"] is False


@pytest.mark.parametrize("invalid_repeat", [0, -1, 2.5, True])
def test_invalid_evaluation_action_repeat(invalid_repeat):

    agent = RecordingEvaluationAgent()

    with pytest.raises(ValueError):

        evaluate(agent, episodes=1, action_repeat=invalid_repeat)


def test_evaluation_suite_action_repeat(tmp_path):

    from evaluate_suite import evaluate_suite

    agent = RecordingEvaluationAgent()

    rows, summaries = evaluate_suite(
        agent_factory=lambda: agent,
        agent_name="action_repeat_test",
        output_dir=tmp_path,
        seeds=[42],
        episodes_per_track=1,
        max_episode_steps=23,
        action_repeat=10,
    )

    assert len(rows) == 1

    assert len(summaries) == 2

    assert len(agent.decisions) == 3

    assert rows[0]["episode_steps"] == 23

    assert rows[0]["timed_out"] is True


def test_evaluation_automatic_action_repeat():

    agent = RecordingEvaluationAgent()

    agent.action_repeat = 10

    results = evaluate(agent, episodes=1, max_episode_steps=23)

    assert len(agent.decisions) == 3

    assert results[0]["action_repeat"] == 10

    assert results[0]["policy_decisions"] == 3

    assert results[0]["episode_steps"] == 23


def test_evaluation_automatic_default_repeat():

    agent = RecordingEvaluationAgent()

    results = evaluate(agent, episodes=1, max_episode_steps=12)

    assert len(agent.decisions) == 12

    assert results[0]["action_repeat"] == 1

    assert results[0]["policy_decisions"] == 12


def test_evaluation_matching_action_repeat():

    agent = RecordingEvaluationAgent()

    agent.action_repeat = 5

    results = evaluate(agent, episodes=1, max_episode_steps=12, action_repeat=5)

    assert len(agent.decisions) == 3

    assert results[0]["action_repeat"] == 5

    assert results[0]["policy_decisions"] == 3


@pytest.mark.parametrize(
    "model_repeat, evaluation_repeat",
    [
        (10, 1),
        (1, 10),
        (5, 10),
    ],
)
def test_evaluation_action_repeat_mismatch(model_repeat, evaluation_repeat):

    agent = RecordingEvaluationAgent()

    agent.action_repeat = model_repeat

    with pytest.raises(ValueError, match="does not match"):

        evaluate(
            agent, episodes=1, max_episode_steps=10, action_repeat=evaluation_repeat
        )

    assert len(agent.decisions) == 0


def test_loaded_model_automatic_evaluation(tmp_path):

    from agents.q_learning import QLearningAgent

    import numpy as np

    original = QLearningAgent(action_repeat=10)

    model_path = tmp_path / "temporal_agent.npz"

    original.save(model_path)

    restored = QLearningAgent()

    restored.load(model_path)

    original_table = restored.q_table.copy()

    results = evaluate(restored, episodes=1, max_episode_steps=23)

    assert restored.action_repeat == 10

    assert results[0]["action_repeat"] == 10

    assert results[0]["policy_decisions"] == 3

    assert results[0]["episode_steps"] == 23

    np.testing.assert_array_equal(restored.q_table, original_table)


def test_evaluation_suite_automatic_repeat(tmp_path):

    from evaluate_suite import evaluate_suite

    agent = RecordingEvaluationAgent()

    agent.action_repeat = 10

    rows, summaries = evaluate_suite(
        agent_factory=lambda: agent,
        agent_name="automatic_repeat_test",
        output_dir=tmp_path,
        seeds=[42],
        episodes_per_track=1,
        max_episode_steps=23,
    )

    assert len(agent.decisions) == 3

    assert rows[0]["action_repeat"] == 10

    assert rows[0]["policy_decisions"] == 3

    assert len(summaries) == 2


class RecordingDynamicsEvaluationAgent(DynamicsQLearningAgent):
    """Record transformed observations during frozen evaluation."""

    def __init__(self, action_repeat=1):

        super().__init__(action_repeat=action_repeat)

        self.transformations = []
        self.decisions = []
        self.epsilons = []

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
        self.epsilons.append(epsilon)

        # Deterministic acceleration for observation tests
        return 3

    def update(self, *args, **kwargs):

        raise AssertionError("Evaluation must not perform learning updates")

    def update_block(self, *args, **kwargs):

        raise AssertionError("Evaluation must not perform block learning updates")


def test_evaluation_transforms_dynamics_observations():

    agent = RecordingDynamicsEvaluationAgent()

    results = evaluate(
        agent,
        episodes=1,
        max_episode_steps=10,
        track_seed=42,
    )

    assert len(results) == 1
    assert results[0]["episode_steps"] == 10

    # One reset plus ten physics observations
    assert len(agent.transformations) == 11

    assert len(agent.decisions) == 10

    assert agent.transformations[0]["previous"] is None
    assert agent.decisions[0][4] == 0.0

    assert set(agent.epsilons) == {0.0}

    for i in range(10):

        current = agent.transformations[i]
        following = agent.transformations[i + 1]

        np.testing.assert_array_equal(following["previous"], current["raw"])

        expected_delta = float(following["raw"][2]) - float(current["raw"][2])

        assert following["transformed"][4] == pytest.approx(expected_delta)

        np.testing.assert_array_equal(agent.decisions[i], current["transformed"])


def test_evaluation_resets_dynamics_history():

    agent = RecordingDynamicsEvaluationAgent()

    results = evaluate(
        agent,
        episodes=3,
        max_episode_steps=5,
        track_seed=42,
    )

    resets = [record for record in agent.transformations if record["previous"] is None]

    assert len(results) == 3
    assert len(resets) == 3

    assert len(agent.transformations) == 18
    assert len(agent.decisions) == 15

    for record in resets:

        assert record["transformed"][4] == 0.0

    for index in (0, 5, 10):

        assert agent.decisions[index][4] == 0.0


def test_evaluation_dynamics_consecutive_physics_steps():

    agent = RecordingDynamicsEvaluationAgent(action_repeat=5)

    results = evaluate(
        agent,
        episodes=1,
        max_episode_steps=12,
        track_seed=42,
    )

    assert results[0]["episode_steps"] == 12
    assert results[0]["action_repeat"] == 5
    assert results[0]["policy_decisions"] == 3

    assert len(agent.transformations) == 13
    assert len(agent.decisions) == 3

    for i in range(1, 13):

        current = agent.transformations[i]
        previous = agent.transformations[i - 1]

        np.testing.assert_array_equal(current["previous"], previous["raw"])

    for decision, index in enumerate((0, 5, 10)):

        np.testing.assert_array_equal(
            agent.decisions[decision], agent.transformations[index]["transformed"]
        )


def test_evaluation_dynamics_preserves_q_table():

    agent = DynamicsQLearningAgent()

    # Make acceleration the unique greedy action.
    agent.q_table[..., 3] = 1.0

    original_table = agent.q_table.copy()

    results = evaluate(
        agent,
        episodes=2,
        max_episode_steps=10,
        track_seed=42,
    )

    assert len(results) == 2

    assert all(row["episode_steps"] == 10 for row in results)

    np.testing.assert_array_equal(agent.q_table, original_table)


def test_evaluation_rejects_invalid_transform_method():

    agent = RandomTestAgent()

    agent.transform_state = 123

    with pytest.raises(TypeError, match="transform_state"):

        evaluate(
            agent,
            episodes=1,
            max_episode_steps=5,
            track_seed=42,
        )


def test_evaluation_suite_dynamics_integration(tmp_path):

    from evaluate_suite import evaluate_suite

    agent = RecordingDynamicsEvaluationAgent()

    rows, summaries = evaluate_suite(
        agent_factory=lambda: agent,
        agent_name="dynamics_evaluation_test",
        output_dir=tmp_path,
        seeds=[42],
        episodes_per_track=2,
        max_episode_steps=5,
    )

    assert len(rows) == 2
    assert len(summaries) == 2

    assert len(agent.decisions) == 10
    assert len(agent.transformations) == 12

    assert set(agent.epsilons) == {0.0}

    assert agent.decisions[0][4] == 0.0
    assert agent.decisions[5][4] == 0.0
