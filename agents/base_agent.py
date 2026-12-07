from abc import ABC, abstractmethod


class BaseAgent(ABC):

    @abstractmethod
    def select_action(self, state, epsilon=0.0):
        """Select an action from the current state."""
        pass

    @abstractmethod
    def update(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):
        """Update the agent using its experience."""
        pass

    @abstractmethod
    def save(self, filepath):
        """Save learned parameters."""
        pass

    @abstractmethod
    def load(self, filepath):
        """Load learned parameters."""
        pass
