"""Semi-gradient Q-learning for autonomous racing.

The original agent uses Gaussian features. The alignment agent in
approx_alignment.py overrides features() and FEATURE_SIZE, but reuses
the scoring, action selection and weight updates below.
"""
import numpy as np
from agents.base_agent import BaseAgent
from config import STATE_SIZE, NUM_ACTIONS, DISCOUNT_FACTOR, TRAINING_SEED

class ApproximateQLearningAgent(BaseAgent):
    # Learn one vector of feature weights for each driving action
    FEATURE_SIZE = 1006

    # Original model: bias + 5 inputs, 5^4 grid values and 15*(7+9+9) pairs
    FEATURE_VERSION = "rbf-v4-v3plus-fine-heading-pairs"

    # Narrower Gaussians near zero distinguish small steering corrections
    HEADING_CENTERS = np.array([
        -1., -.65, -.40, -.25, -.15, -.08, -.04, 0.,
        .04, .08, .15, .25, .40, .65, 1.
    ])
    HEADING_WIDTHS = np.array([
        .25, .18, .12, .08, .05, .035, .025, .025,
        .025, .035, .05, .08, .12, .18, .25
    ])

    SPEED_CENTERS = np.linspace(0., 1., 7)
    SIGNED_CENTERS = np.linspace(-1., 1., 9)

    # Grid axes: speed, heading error, track offset and road curvature
    CENTERS = (np.linspace(0., 1., 5),) + (np.linspace(-1., 1., 5),) * 3
    WIDTHS = (0.18, 0.35, 0.35, 0.35)

    def _grid_features(self, state):
        s = np.asarray(state, dtype=np.float64)
        if s.shape != (5,) or not np.all(np.isfinite(s)):
            raise ValueError(f'Invalid state: {s}')
        if np.any(s < np.array([0., -1., -1., -1., 0.]) - 1e-6) or np.any(s > 1. + 1e-6):
            raise ValueError(f'State outside shared observation range: {s}')
        # Boundary proximity is abs(offset) by the shared specification.
        # Include it in the raw features, but avoid duplicating the local grid axis.
        z = [np.exp(-0.5 * ((value - centers) / width)**2)
             for value, centers, width in zip(s[:4], self.CENTERS, self.WIDTHS)]
        local = (z[0][:, None, None, None] * z[1][None, :, None, None]
                 * z[2][None, None, :, None] * z[3][None, None, None, :]).ravel()
        local /= np.linalg.norm(local)
        return np.concatenate((0.1 * np.r_[1., s], local))

    @staticmethod
    def _basis(value, centers, widths):
        # Measure how closely one observation matches each Gaussian center
        values = np.exp(-0.5 * ((value - centers) / widths) ** 2)
        return values / np.linalg.norm(values)

    def features(self, state):
        # Pair heading error with speed, offset and curvature separately
        base = self._grid_features(state)
        speed, heading, offset, curvature, _ = np.asarray(state, dtype=np.float64)
        h = self._basis(heading, self.HEADING_CENTERS, self.HEADING_WIDTHS)
        v = self._basis(speed, self.SPEED_CENTERS, .13)
        o = self._basis(offset, self.SIGNED_CENTERS, .18)
        c = self._basis(curvature, self.SIGNED_CENTERS, .18)

        # Give the grid half the squared norm and each pair group one sixth
        # Keep the feature order fixed so saved weights retain their meaning
        return np.concatenate((
            base[:6],
            base[6:] * np.sqrt(.5),
            np.outer(h, v).ravel() / np.sqrt(6.),
            np.outer(h, o).ravel() / np.sqrt(6.),
            np.outer(h, c).ravel() / np.sqrt(6.),
        ))

    def __init__(self, seed=TRAINING_SEED, learning_rate=0.01):
        if STATE_SIZE != 5:
            raise ValueError('Expected five shared state features')
        if not np.isfinite(learning_rate) or not 0 < learning_rate <= 1:
            raise ValueError('Invalid learning rate')

        # Each row belongs to one action. Subclasses set their own feature count
        self.weights = np.zeros((NUM_ACTIONS, self.FEATURE_SIZE), dtype=np.float64)
        self.learning_rate = learning_rate
        self.discount_factor = DISCOUNT_FACTOR
        self.rng = np.random.default_rng(seed)

    def get_q_values(self, state):
        q = self.weights @ self.features(state)
        if not np.all(np.isfinite(q)):
            raise FloatingPointError('Nonfinite Q-values')
        return q

    def select_action(self, state, epsilon=0.0):
        if not 0 <= epsilon <= 1:
            raise ValueError('Invalid epsilon')
        q = self.get_q_values(state)
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(NUM_ACTIONS))

        # Break ties randomly during exploration and consistently in evaluation
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best) if epsilon > 0 else best[0])

    def update(self, state, action, reward, next_state, terminated):
        if not isinstance(action, (int, np.integer)) or not 0 <= action < NUM_ACTIONS:
            raise ValueError('Invalid action')
        if not np.isfinite(reward):
            raise ValueError('Nonfinite reward')
        phi = self.features(state)
        # A terminal state has no future reward. Otherwise include the best
        # estimated return from the next state, discounted by the caller's factor
        target = float(reward)
        if not terminated:
            target += self.discount_factor * self.get_q_values(next_state).max()

        # TD error = target return minus the current prediction
        error = target - self.weights[action] @ phi
        # Only active features change. Other states that share those features
        # will also receive a different score for this action
        candidate = self.weights[action] + self.learning_rate * error * phi
        if not np.isfinite(error) or not np.all(np.isfinite(candidate)):
            raise FloatingPointError('Nonfinite TD update')
        self.weights[action] = candidate

    def save(self, filepath):
        # Save the learned weights in NumPy format without pickling
        from pathlib import Path
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if not np.all(np.isfinite(self.weights)):
            raise ValueError('Nonfinite weights')
        with filepath.open('wb') as file:
            np.save(file, self.weights, allow_pickle=False)

    def load(self, filepath):
        # Check dimensions and numeric values before replacing current weights
        weights = np.load(filepath, allow_pickle=False)
        if weights.shape != self.weights.shape or weights.dtype.kind not in 'fiu' or not np.all(np.isfinite(weights)):
            raise ValueError('Invalid or incompatible model weights')
        self.weights = weights.astype(np.float64)