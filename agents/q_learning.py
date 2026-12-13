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

# State discretization boundaries
STATE_BIN_EDGES = (
    # Speed
    (0.05, 0.15, 0.25, 0.35, 0.50),
    # Heading error
    (-0.20, -0.10, -0.04, -0.015, 0.015, 0.04, 0.10, 0.20),
    # Track offset
    (-0.75, -0.40, -0.15, 0.15, 0.40, 0.75),
    # Upcoming curvature
    (-0.40, -0.15, -0.04, 0.04, 0.15, 0.40),
    # Boundary proximity
    (0.15, 0.40, 0.75),
)

# Number of discrete bins per feature
STATE_BIN_COUNTS = tuple(len(edges) + 1 for edges in STATE_BIN_EDGES)

# Compact discretization for improved sample efficiency
COMPACT_BIN_EDGES = (
    # Speed
    (0.005, 0.10, 0.25, 0.40),
    # Heading error
    (-0.35, -0.12, -0.025, 0.025, 0.12, 0.35),
    # Track offset
    (-0.60, -0.20, 0.20, 0.60),
    # Upcoming curvature
    (-0.25, -0.05, 0.05, 0.25),
    # Boundary proximity
    (0.20, 0.60),
)

COMPACT_BIN_COUNTS = tuple(len(edges) + 1 for edges in COMPACT_BIN_EDGES)


def discretize_state(state, bin_edges=STATE_BIN_EDGES):
    """Convert continuous features into discrete state indices."""

    state = np.asarray(state, dtype=np.float64)

    # Validate state dimensions
    if state.shape != (STATE_SIZE,):
        raise ValueError(f"Expected state shape ({STATE_SIZE},), " f"got {state.shape}")

    # Reject invalid numerical values
    if not np.all(np.isfinite(state)):
        raise ValueError("State contains non-finite values")

    # Assign each feature to its corresponding bin
    discrete_state = tuple(
        int(np.searchsorted(edges, value, side="right"))
        for value, edges in zip(state, bin_edges)
    )

    return discrete_state


class QLearningAgent(BaseAgent):
    """Tabular Q-Learning agent for autonomous racing."""

    bin_edges = STATE_BIN_EDGES
    bin_counts = STATE_BIN_COUNTS

    def __init__(
        self,
        learning_rate=LEARNING_RATE,
        discount_factor=DISCOUNT_FACTOR,
        seed=TRAINING_SEED,
    ):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        # Reproducible random number generator
        self.rng = np.random.default_rng(seed)

        # Initialize the multidimensional Q-table
        self.q_table = np.zeros(self.bin_counts + (NUM_ACTIONS,), dtype=np.float64)

    def select_action(self, state, epsilon=0.0):
        """Select an action using an epsilon-greedy policy."""

        # Validate exploration probability
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("Epsilon must be between 0 and 1")

        # Convert continuous state into discrete bins
        discrete_state = discretize_state(state, self.bin_edges)

        # Exploration: select a random action
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return int(self.rng.integers(NUM_ACTIONS))

        # Retrieve Q-values for the current state
        q_values = self.q_table[discrete_state]

        # Evaluation: deterministic greedy selection
        if epsilon == 0.0:
            return int(np.argmax(q_values))

        # Training: randomly break ties between best actions
        best_actions = np.flatnonzero(q_values == np.max(q_values))

        return int(self.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, terminated):
        """Update the Q-table using the Q-Learning equation."""

        # Validate action
        if not isinstance(action, (int, np.integer)):
            raise ValueError("Action must be an integer")

        if not 0 <= action < NUM_ACTIONS:
            raise ValueError("Invalid action")

        # Validate reward
        if not np.isfinite(reward):
            raise ValueError("Reward must be finite")

        # Discretize the current state
        discrete_state = discretize_state(state, self.bin_edges)

        # Construct the state-action index
        state_action = discrete_state + (int(action),)

        # Retrieve the current Q-value
        current_q = self.q_table[state_action]

        # Calculate the target
        if terminated:
            target_q = reward

        else:
            discrete_next_state = discretize_state(next_state, self.bin_edges)

            max_next_q = np.max(self.q_table[discrete_next_state])

            target_q = reward + self.discount_factor * max_next_q

        # Calculate temporal difference error
        td_error = target_q - current_q

        # Update the selected Q-value
        self.q_table[state_action] = current_q + self.learning_rate * td_error

    def save(self, filepath):
        """Save the learned Q-table and state configuration."""

        filepath = Path(filepath)

        filepath.parent.mkdir(parents=True, exist_ok=True)

        if filepath.suffix != ".npz":
            raise ValueError("Model file must use .npz extension")

        # Use the current agent's bin boundaries
        bin_edges = np.concatenate(self.bin_edges)

        np.savez_compressed(
            filepath,
            q_table=self.q_table,
            bin_counts=np.asarray(self.bin_counts),
            bin_edges=bin_edges,
        )

    def load(self, filepath):
        """Load and validate a previously saved Q-table."""

        filepath = Path(filepath)

        with np.load(filepath, allow_pickle=False) as model:

            saved_q_table = np.asarray(model["q_table"], dtype=np.float64)

            saved_bin_counts = model["bin_counts"]
            saved_bin_edges = model["bin_edges"]

        # Validate Q-table dimensions
        expected_shape = self.bin_counts + (NUM_ACTIONS,)

        if saved_q_table.shape != expected_shape:
            raise ValueError("Saved Q-table has incompatible dimensions")

        # Validate bin counts
        if not np.array_equal(saved_bin_counts, np.asarray(self.bin_counts)):
            raise ValueError("Saved model has incompatible bin counts")

        # Validate bin boundaries
        if not np.array_equal(saved_bin_edges, np.concatenate(self.bin_edges)):
            raise ValueError("Saved model has incompatible bin boundaries")

        # Reject invalid Q-values
        if not np.all(np.isfinite(saved_q_table)):
            raise ValueError("Saved Q-table contains non-finite values")

        # Restore learned Q-values
        self.q_table = saved_q_table.copy()


class CompactQLearningAgent(QLearningAgent):
    """Q-Learning with a compact state representation."""

    bin_edges = COMPACT_BIN_EDGES
    bin_counts = COMPACT_BIN_COUNTS
