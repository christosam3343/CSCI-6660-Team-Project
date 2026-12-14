"""Tabular Q-learning shared by the racing agents."""

from pathlib import Path

import numpy as np

from config import (
    STATE_SIZE,
    NUM_ACTIONS,
    TRAINING_SEED,
    LEARNING_RATE,
    DISCOUNT_FACTOR,
)
from agents.base_agent import BaseAgent
from agents.dynamics_features import build_dynamics_state

# Keep the bins in the same order as the observations from the simulator.
STATE_BIN_EDGES = (
    (0.05, 0.15, 0.25, 0.35, 0.50),  # speed
    (-0.20, -0.10, -0.04, -0.015, 0.015, 0.04, 0.10, 0.20),  # heading error
    (-0.75, -0.40, -0.15, 0.15, 0.40, 0.75),  # track offset
    (-0.40, -0.15, -0.04, 0.04, 0.15, 0.40),  # upcoming curvature
    (0.15, 0.40, 0.75),  # boundary proximity
)
STATE_BIN_COUNTS = tuple(len(edges) + 1 for edges in STATE_BIN_EDGES)

# The change in offset tells us which way the car is drifting.
DYNAMICS_OFFSET_THRESHOLD = 0.001
DYNAMICS_BIN_EDGES = STATE_BIN_EDGES[:4] + (
    (-DYNAMICS_OFFSET_THRESHOLD, DYNAMICS_OFFSET_THRESHOLD),
)
DYNAMICS_BIN_COUNTS = tuple(len(edges) + 1 for edges in DYNAMICS_BIN_EDGES)

# The compact table groups more driving situations together.
COMPACT_BIN_EDGES = (
    (0.005, 0.10, 0.25, 0.40),
    (-0.35, -0.12, -0.025, 0.025, 0.12, 0.35),
    (-0.60, -0.20, 0.20, 0.60),
    (-0.25, -0.05, 0.05, 0.25),
    (0.20, 0.60),
)
COMPACT_BIN_COUNTS = tuple(len(edges) + 1 for edges in COMPACT_BIN_EDGES)


def discretize_state(state, bin_edges=STATE_BIN_EDGES):
    """Find the Q-table row for this observation."""
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"Expected state shape ({STATE_SIZE},), got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError("State contains non-finite values")

    # At a cutoff, use the higher bin.
    discrete_state = tuple(
        int(np.searchsorted(edges, value, side="right"))
        for value, edges in zip(state, bin_edges)
    )
    return discrete_state


class QLearningAgent(BaseAgent):
    """Each state has one Q-value per driving action."""

    bin_edges = STATE_BIN_EDGES
    bin_counts = STATE_BIN_COUNTS

    def __init__(
        self,
        learning_rate=LEARNING_RATE,
        discount_factor=DISCOUNT_FACTOR,
        seed=TRAINING_SEED,
        action_repeat=1,
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.action_repeat = self.validate_action_repeat(action_repeat)
        self.rng = np.random.default_rng(seed)

        # alignment_pilot.py uses 675 states (5 x 5 x 3 x 3 x 3) and 5 actions.
        self.q_table = np.zeros(self.bin_counts + (NUM_ACTIONS,), dtype=np.float64)

    @staticmethod
    def validate_action_repeat(action_repeat):
        """Check how many steps the car holds each action."""
        if (
            isinstance(action_repeat, bool)
            or not isinstance(action_repeat, (int, np.integer))
            or action_repeat < 1
        ):
            raise ValueError("action_repeat must be a positive integer")
        return int(action_repeat)

    def select_action(self, state, epsilon=0.0):
        """Try a random action with probability epsilon, otherwise pick a best action."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("Epsilon must be between 0 and 1")

        discrete_state = discretize_state(state, self.bin_edges)
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(NUM_ACTIONS))

        q_values = self.q_table[discrete_state]
        if epsilon == 0.0:
            # Break ties the same way on every evaluation run.
            return int(np.argmax(q_values))

        # All actions start at zero. Always picking the first tie would favor coasting.
        best_actions = np.flatnonzero(q_values == np.max(q_values))
        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, terminated):
        """One step is just a block with one reward."""
        self.update_block(
            state=state,
            action=action,
            rewards=(reward,),
            next_state=next_state,
            terminated=terminated,
        )

    def update_block(self, state, action, rewards, next_state, terminated):
        """Learn from all the rewards collected while holding one action."""
        if not isinstance(action, (int, np.integer)):
            raise ValueError("Action must be an integer")
        if not 0 <= action < NUM_ACTIONS:
            raise ValueError("Invalid action")
        if len(rewards) == 0:
            raise ValueError("At least one reward is required")

        # A crash can cut a three-step action short, so count only the steps we took.
        discounted_reward = 0.0
        discount = 1.0
        for reward in rewards:
            if not np.isfinite(reward):
                raise ValueError("Reward must be finite")
            discounted_reward += discount * reward
            discount *= self.discount_factor

        # Use the state from before the car moved.
        discrete_state = discretize_state(state, self.bin_edges)
        state_action = discrete_state + (int(action),)
        current_q = self.q_table[state_action]

        # After a terminal step there are no more rewards to estimate.
        if terminated:
            target_q = discounted_reward
        else:
            discrete_next_state = discretize_state(next_state, self.bin_edges)
            max_next_q = np.max(self.q_table[discrete_next_state])
            target_q = discounted_reward + discount * max_next_q

        # Move this one Q-value partway toward the target.
        td_error = target_q - current_q
        self.q_table[state_action] = current_q + self.learning_rate * td_error

    def save(self, filepath):
        """Save the table, bin boundaries and action repeat together."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if filepath.suffix != ".npz":
            raise ValueError("Model file must use .npz extension")

        bin_edges = np.concatenate(self.bin_edges)
        np.savez_compressed(
            filepath,
            q_table=self.q_table,
            bin_counts=np.asarray(self.bin_counts),
            bin_edges=bin_edges,
            action_repeat=np.asarray(
                self.validate_action_repeat(self.action_repeat),
                dtype=np.int64,
            ),
        )

    def load(self, filepath):
        """Load a checkpoint only if it matches this agent's bins."""
        filepath = Path(filepath)
        with np.load(filepath, allow_pickle=False) as model:
            saved_q_table = np.asarray(model["q_table"], dtype=np.float64)
            saved_bin_counts = model["bin_counts"]
            saved_bin_edges = model["bin_edges"]

            if "action_repeat" in model.files:
                repeat_value = model["action_repeat"]
                if repeat_value.shape != () or repeat_value.dtype.kind not in (
                    "i",
                    "u",
                ):
                    raise ValueError("Invalid saved action_repeat metadata")
                saved_action_repeat = self.validate_action_repeat(repeat_value.item())
            else:
                # The first models chose a new action on every step.
                saved_action_repeat = 1

        # Two tables can have the same shape but different cutoffs.
        expected_shape = self.bin_counts + (NUM_ACTIONS,)
        if saved_q_table.shape != expected_shape:
            raise ValueError("Saved Q-table has incompatible dimensions")
        if not np.array_equal(saved_bin_counts, np.asarray(self.bin_counts)):
            raise ValueError("Saved model has incompatible bin counts")
        if not np.array_equal(saved_bin_edges, np.concatenate(self.bin_edges)):
            raise ValueError("Saved model has incompatible bin boundaries")
        if not np.all(np.isfinite(saved_q_table)):
            raise ValueError("Saved Q-table contains non-finite values")

        self.q_table = saved_q_table.copy()
        self.action_repeat = saved_action_repeat


class CompactQLearningAgent(QLearningAgent):
    """Use fewer bins for the same five observations."""

    bin_edges = COMPACT_BIN_EDGES
    bin_counts = COMPACT_BIN_COUNTS


class DynamicsQLearningAgent(QLearningAgent):
    """Track sideways motion in place of boundary proximity."""

    bin_edges = DYNAMICS_BIN_EDGES
    bin_counts = DYNAMICS_BIN_COUNTS

    @staticmethod
    def transform_state(state, previous_state=None):
        """Use the previous offset to work out how far the car drifted."""
        return build_dynamics_state(state, previous_state)
