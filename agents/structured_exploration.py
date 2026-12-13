import numpy as np

from config import NUM_ACTIONS, MAX_EPISODE_STEPS
from agents.q_learning import discretize_state


class StructuredExploration:
    """Training-only wrapper for sustained exploration."""

    def __init__(self, agent, block_steps=8, max_episode_steps=MAX_EPISODE_STEPS):
        if block_steps < 1:
            raise ValueError("Block steps must be positive")

        self.agent = agent
        self.block_steps = block_steps
        self.max_episode_steps = max_episode_steps

        # Preserve optional observation preprocessing
        # provided by the underlying learning agent.
        self.transform_state = getattr(agent, "transform_state", None)

        self._remaining = 0
        self._action = None
        self._episode_steps = 0

    def select_action(self, state, epsilon=0.0):
        """Select actions using block-based exploration."""

        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("Invalid epsilon")

        # Evaluation remains deterministic
        if epsilon == 0.0:
            self._remaining = 0
            self._action = None

            return self.agent.select_action(state, epsilon=0.0)

        # Begin a new exploration block
        if self._remaining == 0:

            self._remaining = self.block_steps

            if self.agent.rng.random() < epsilon:

                self._action = int(self.agent.rng.integers(NUM_ACTIONS))

            else:
                self._action = None

        self._remaining -= 1

        # Sustain the randomly selected action
        if self._action is not None:
            return self._action

        # Exploit learned Q-values
        index = discretize_state(state, self.agent.bin_edges)

        q_values = self.agent.q_table[index]

        best_actions = np.flatnonzero(q_values == np.max(q_values))

        return int(self.agent.rng.choice(best_actions))

    def update(self, state, action, reward, next_state, terminated):
        """Delegate learning to the original Q-Learning agent."""

        self.agent.update(state, action, reward, next_state, terminated)

        self._episode_steps += 1

        # Reset exploration at episode boundaries
        if terminated or self._episode_steps >= self.max_episode_steps:
            self._remaining = 0
            self._action = None
            self._episode_steps = 0
