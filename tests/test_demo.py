"""Integration tests for the racing demonstration."""

import sys

from types import SimpleNamespace

import numpy as np
import pytest

import demo

from agents.q_learning import (
    QLearningAgent,
    DynamicsQLearningAgent,
)


class RecordingRenderer:
    """Capture displayed observations without opening a window."""

    def __init__(self, env):

        self.frames = []
        self.closed = False

    def render(self, steps, state, info, action_name):

        self.frames.append(
            {
                "steps": steps,
                "state": state.copy(),
                "action_name": action_name,
            }
        )

    def close(self):

        self.closed = True


def test_demo_dynamics_observations_and_reset(
    tmp_path,
    monkeypatch,
):

    model = tmp_path / "dynamics.npz"

    agent = DynamicsQLearningAgent()

    # Force acceleration as the greedy action.
    agent.q_table[..., 3] = 1.0

    agent.save(model)

    decisions = []
    transformations = []
    renderers = []

    original_transform = DynamicsQLearningAgent.transform_state

    original_select = DynamicsQLearningAgent.select_action

    def record_transform(state, previous_state=None):

        transformed = original_transform(state, previous_state)

        transformations.append(
            {
                "raw": state.copy(),
                "previous": (None if previous_state is None else previous_state.copy()),
                "transformed": transformed.copy(),
            }
        )

        return transformed

    def record_action(self, state, epsilon=0.0):

        decisions.append(state.copy())

        assert epsilon == 0.0

        return original_select(self, state, epsilon)

    def create_renderer(env):

        renderer = RecordingRenderer(env)

        renderers.append(renderer)

        return renderer

    monkeypatch.setattr(
        DynamicsQLearningAgent,
        "transform_state",
        staticmethod(record_transform),
    )

    monkeypatch.setattr(
        DynamicsQLearningAgent,
        "select_action",
        record_action,
    )

    monkeypatch.setattr(demo, "TrackRenderer", create_renderer)

    monkeypatch.setattr(
        demo.pygame.display,
        "set_caption",
        lambda *args: None,
    )

    # Execute three frames, reset, then execute two more.
    events = iter(
        [
            [],
            [],
            [],
            [
                SimpleNamespace(
                    type=demo.pygame.KEYDOWN,
                    key=demo.pygame.K_r,
                )
            ],
            [],
            [SimpleNamespace(type=demo.pygame.QUIT)],
        ]
    )

    monkeypatch.setattr(
        demo.pygame.event,
        "get",
        lambda: next(events),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo.py",
            "--agent",
            "q_learning",
            "--seed",
            "42",
            "--discretization",
            "dynamics",
            "--model",
            str(model),
        ],
    )

    demo.main()

    assert len(renderers) == 1

    renderer = renderers[0]

    assert renderer.closed is True

    assert len(renderer.frames) == 5
    assert len(decisions) == 5

    # Two resets plus five physics steps.
    assert len(transformations) == 7

    assert transformations[0]["previous"] is None
    assert transformations[4]["previous"] is None

    assert decisions[0][4] == 0.0
    assert decisions[3][4] == 0.0

    assert [frame["steps"] for frame in renderer.frames] == [1, 2, 3, 1, 2]

    # Agent receives transformed observations.
    decision_indexes = [0, 1, 2, 4, 5]

    for decision, index in zip(decisions, decision_indexes):

        np.testing.assert_array_equal(decision, transformations[index]["transformed"])

    # Renderer receives original environment observations.
    frame_indexes = [1, 2, 3, 5, 6]

    for frame, index in zip(renderer.frames, frame_indexes):

        np.testing.assert_array_equal(frame["state"], transformations[index]["raw"])

    # Verify movement history within each episode.
    for current, previous in (
        (1, 0),
        (2, 1),
        (3, 2),
        (5, 4),
        (6, 5),
    ):

        np.testing.assert_array_equal(
            transformations[current]["previous"], transformations[previous]["raw"]
        )


def test_demo_rejects_incompatible_dynamics_model(
    tmp_path,
    monkeypatch,
    capsys,
):

    model = tmp_path / "original.npz"

    QLearningAgent().save(model)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo.py",
            "--agent",
            "q_learning",
            "--discretization",
            "dynamics",
            "--model",
            str(model),
        ],
    )

    with pytest.raises(SystemExit) as error:

        demo.main()

    assert error.value.code == 2

    captured = capsys.readouterr()

    assert "incompatible dimensions" in captured.err


def test_demo_requires_model_for_q_learning(
    monkeypatch,
    capsys,
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo.py",
            "--agent",
            "q_learning",
        ],
    )

    with pytest.raises(SystemExit) as error:

        demo.main()

    assert error.value.code == 2

    captured = capsys.readouterr()

    assert "requires --model" in captured.err
