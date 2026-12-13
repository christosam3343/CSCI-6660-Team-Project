import pytest

from reward_shaping import RewardShaper
from train import train


def test_aligned_moving_vehicle():

    shaper = RewardShaper()

    state = [0.25, 0.0, 0.0, 0.0, 0.0]

    assert shaper.adjustment(state) == 0.0


def test_heading_and_offset_penalty():

    shaper = RewardShaper()

    state = [0.25, -0.5, 0.4, 0.0, 0.4]

    # Heading cost: 0.02 * 0.5 = 0.01
    # Offset cost: 0.01 * 0.4 = 0.004

    assert shaper.adjustment(state) == pytest.approx(-0.014)


def test_stationary_grace_period():

    shaper = RewardShaper()

    state = [0.0, 0.0, 0.0, 0.0, 0.0]

    for _ in range(24):

        assert shaper.adjustment(state) == 0.0

    assert shaper.adjustment(state) == pytest.approx(-0.02)


def test_movement_resets_stationary_counter():

    shaper = RewardShaper()

    stationary = [0.0, 0.0, 0.0, 0.0, 0.0]

    moving = [0.25, 0.0, 0.0, 0.0, 0.0]

    for _ in range(30):

        shaper.adjustment(stationary)

    assert shaper.stationary_steps == 30

    assert shaper.adjustment(moving) == 0.0

    assert shaper.stationary_steps == 0


def test_episode_reset():

    shaper = RewardShaper()

    state = [0.0, 0.0, 0.0, 0.0, 0.0]

    for _ in range(30):

        shaper.adjustment(state)

    shaper.reset()

    assert shaper.stationary_steps == 0

    assert shaper.adjustment(state) == 0.0


def test_penalty_is_bounded():

    shaper = RewardShaper()

    state = [0.0, -1.0, 1.0, 0.0, 1.0]

    for _ in range(30):

        adjustment = shaper.adjustment(state)

    assert adjustment == pytest.approx(-0.05)


class RecordingAgent:

    def __init__(self):

        self.rewards = []

    def select_action(self, state, epsilon=0.0):

        return 0

    def update(self, state, action, reward, next_state, terminated):

        self.rewards.append(reward)


def test_training_reward_integration():

    original_agent = RecordingAgent()
    shaped_agent = RecordingAgent()

    original = train(
        original_agent, total_steps=60, max_episode_steps=30, reward_shaping=False
    )

    shaped = train(
        shaped_agent, total_steps=60, max_episode_steps=30, reward_shaping=True
    )

    assert len(original) == len(shaped) == 2

    assert len(original_agent.rewards) == 60
    assert len(shaped_agent.rewards) == 60

    for before, after in zip(original, shaped):

        # Original evaluation reward remains unchanged
        assert before["total_reward"] == pytest.approx(after["total_reward"])

        # Shaping changes the learning reward
        assert after["shaping_total"] < 0

        assert before["shaping_total"] == 0

        assert after["training_total_reward"] == pytest.approx(
            after["total_reward"] + after["shaping_total"]
        )

    # The learning agent receives shaped rewards
    assert sum(shaped_agent.rewards) == pytest.approx(
        sum(row["training_total_reward"] for row in shaped)
    )

    # Stationary counters reset between episodes
    assert shaped[0]["shaping_total"] == pytest.approx(shaped[1]["shaping_total"])
