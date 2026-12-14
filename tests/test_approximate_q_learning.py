import numpy as np
import pytest
from pathlib import Path
from agents.approximate_q_learning import ApproximateQLearningAgent

S = np.array([.513, .015708, -.676746, 0., .676746])
NEXT = np.array([.51, -.028374, -.65, .1, .65])

def test_shape_and_zero_initialization():
    agent = ApproximateQLearningAgent()
    assert agent.weights.shape == (5, 1006)
    assert agent.features(S).shape == (1006,)
    assert np.all(agent.weights == 0)

def test_norm_matches_v3():
    rng = np.random.default_rng(1)
    b = ApproximateQLearningAgent()
    for _ in range(100):
        v, h, o, c = rng.uniform([0,-1,-1,-1], [1,1,1,1])
        s = np.array([v,h,o,c,abs(o)])
        np.testing.assert_allclose(np.linalg.norm(b._grid_features(s)),
                                   np.linalg.norm(b.features(s)), atol=1e-12)
        assert np.isfinite(b.features(s)).all()

def test_heading_resolution():
    other = S.copy()
    other[1] = -.028374
    def cosine(features):
        x, y = features(S), features(other)
        return x @ y / (np.linalg.norm(x)*np.linalg.norm(y))
    agent = ApproximateQLearningAgent()
    assert cosine(agent.features) < cosine(agent._grid_features)

def test_nonterminal_update():
    a = ApproximateQLearningAgent(learning_rate=.01)
    a.weights[1] = a.features(NEXT)
    before = a.weights.copy()
    phi = a.features(S)
    target = .3 + a.discount_factor * max(a.get_q_values(NEXT))
    a.update(S, 2, .3, NEXT, False)
    expected = before.copy()
    expected[2] += .01 * (target - before[2] @ phi) * phi
    np.testing.assert_allclose(a.weights, expected)

def test_terminal_update():
    a = ApproximateQLearningAgent(learning_rate=.01)
    a.weights[1] = 20 * a.features(NEXT)
    before = a.weights.copy()
    a.update(S, 2, -10., None, True)
    expected = before.copy()
    expected[2] -= .1 * a.features(S)
    np.testing.assert_allclose(a.weights, expected)

def test_save_load_and_reject_v3(tmp_path):
    a = ApproximateQLearningAgent()
    a.update(S, 1, 1., NEXT, False)
    p = tmp_path/'model.npy'
    a.save(p)
    b = ApproximateQLearningAgent()
    b.load(p)
    np.testing.assert_array_equal(a.weights, b.weights)
    np.save(p, np.zeros((5, 631)))
    with pytest.raises(ValueError):
        b.load(p)

def test_invalid_state():
    a = ApproximateQLearningAgent()
    for s in ([0,0], [0,np.nan,0,0,0], [0,2,0,0,0]):
        with pytest.raises(ValueError):
            a.features(s)

def test_action_selection():
    a = ApproximateQLearningAgent()
    a.weights[1] = a.features(S)
    assert a.select_action(S, 0.) == 1
    b = ApproximateQLearningAgent(seed=123)
    c = ApproximateQLearningAgent(seed=123)
    assert [b.select_action(S, .5) for _ in range(30)] == [
        c.select_action(S, .5) for _ in range(30)]

def test_saved_pilot_brakes_at_rest():
    """Regression check for the archived pilot, not a desired driving behavior."""
    agent = ApproximateQLearningAgent()
    agent.load(Path(__file__).parent / "fixtures" / "approximate_v4_pilot.npy")
    state = np.array([0., -.37899664, .46722767, .764034, .46722767])
    expected = [-1.98196947, -1.97306702, -1.97509156, -1.96708356, -1.60104575]
    np.testing.assert_allclose(agent.get_q_values(state), expected, atol=1e-5)
    assert agent.select_action(state, epsilon=0.) == 4
