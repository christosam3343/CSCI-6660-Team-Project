import time
import numpy as np

from environment.racing_env import RacingEnv


def run_simulation(actions, skip_pixels):
    """Run identical actions with or without pixel generation."""

    env = RacingEnv(
        skip_pixel_observations=skip_pixels
    )

    history = []

    start = time.perf_counter()

    try:
        state, info = env.reset()

        for action in actions:

            state, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            history.append({
                "state": state.copy(),
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": info.copy(),
                "position": np.array(
                    env.unwrapped.car.hull.position
                ),
                "velocity": np.array(
                    env.unwrapped.car.hull.linearVelocity
                )
            })

            if terminated or truncated:
                env.reset()

    finally:
        env.close()

    elapsed = time.perf_counter() - start

    return history, elapsed


def test_optimization_consistency():

    rng = np.random.default_rng(123)

    actions = rng.integers(0, 5, size=1000)

    original, original_time = run_simulation(
        actions, False
    )

    optimized, optimized_time = run_simulation(
        actions, True
    )

    assert len(original) == len(optimized)

    for before, after in zip(original, optimized):

        np.testing.assert_allclose(
            before["state"],
            after["state"],
            atol=1e-6
        )

        np.testing.assert_allclose(
            before["position"],
            after["position"],
            atol=1e-6
        )

        np.testing.assert_allclose(
            before["velocity"],
            after["velocity"],
            atol=1e-6
        )

        assert before["reward"] == after["reward"]

        assert before["terminated"] == after["terminated"]

        assert before["truncated"] == after["truncated"]

        assert before["info"] == after["info"]

    print("\nPERFORMANCE COMPARISON")
    print(f"Original time:  {original_time:.2f}s")
    print(f"Optimized time: {optimized_time:.2f}s")

    print(
        f"Original speed: "
        f"{1000 / original_time:.2f} steps/s"
    )

    print(
        f"Optimized speed: "
        f"{1000 / optimized_time:.2f} steps/s"
    )

    print(
        f"Speed improvement: "
        f"{original_time / optimized_time:.2f}x"
    )
