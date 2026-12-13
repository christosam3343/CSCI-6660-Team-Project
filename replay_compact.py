"""Reproduce and visualize compact Q-learning training episode 38."""

import csv
import json
import math
import os

from pathlib import Path

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

from agents.q_learning import CompactQLearningAgent
from config import ACTION_NAMES, WINDOW_HEIGHT
from environment.racing_env import RacingEnv
from environment.renderer import TrackRenderer
from train import train

OUTPUT = Path("results/compact_checkpoint_v1")

REPLAY_PATH = OUTPUT / "episode38.json"

TRAINING_PATH = OUTPUT / "training.csv"

TOTAL_STEPS = 100000

TARGET_EPISODE = 38

TRACK_SEED = 42

TRAINING_SEED = 123


class RecordingAgent(CompactQLearningAgent):
    """Record actions without changing the learning algorithm."""

    def __init__(self):

        super().__init__(
            learning_rate=0.1,
            discount_factor=0.99,
            seed=TRAINING_SEED,
            action_repeat=1,
        )

        self.actions = []

    def select_action(self, state, epsilon=0.0):

        action = super().select_action(state, epsilon)

        self.actions.append(int(action))

        return action


class TrainingReplayRenderer(TrackRenderer):
    """Display recorded training information."""

    def draw_telemetry(self, state, info, action_name):

        super().draw_telemetry(state, info, action_name)

        width = self.screen.get_width()

        panel_x = width - self.sidebar_width + 20

        panel_y = 335

        panel_width = self.sidebar_width - 40

        pygame.draw.rect(
            self.screen,
            (13, 37, 29),
            (panel_x, panel_y, panel_width, 172),
            border_radius=6,
        )

        pygame.draw.rect(
            self.screen,
            (63, 170, 130),
            (panel_x, panel_y, panel_width, 172),
            width=1,
            border_radius=6,
        )

        lines = [
            ("TRAINING REPLAY", (75, 245, 170)),
            ("Tabular Q-Learning", (255, 255, 255)),
            ("Compact representation", (205, 225, 215)),
            ("Episode 38", (205, 225, 215)),
            ("Exploration enabled: 5%", (255, 210, 95)),
        ]

        for index, (text, color) in enumerate(lines):

            label = self.info_font.render(text, True, color)

            self.screen.blit(label, (panel_x + 12, panel_y + 10 + index * 30))

        # Replace manual driving instructions with replay controls.
        pygame.draw.rect(
            self.screen,
            (12, 35, 22),
            (0, WINDOW_HEIGHT - 43, 660, 43),
        )

        controls = self.info_font.render(
            "Training Replay  |  SPACE: Pause  |  R: Restart  |  ESC: Exit",
            True,
            (255, 255, 255),
        )

        self.screen.blit(controls, (16, WINDOW_HEIGHT - 36))


def capture_episode():

    print("\nReproducing compact Q-learning training...")

    with TRAINING_PATH.open(newline="", encoding="utf-8") as file:

        historical = list(csv.DictReader(file))

    reference = historical[TARGET_EPISODE - 1]

    assert int(reference["episode"]) == TARGET_EPISODE

    agent = RecordingAgent()

    results = train(
        agent,
        total_steps=TOTAL_STEPS,
        max_episode_steps=3000,
        reward_shaping=False,
        action_repeat=1,
    )

    assert len(agent.actions) == TOTAL_STEPS

    episode = results[TARGET_EPISODE - 1]

    end = episode["global_step"]

    start = end - episode["episode_steps"]

    actions = agent.actions[start:end]

    assert start == 90969
    assert end == 93969
    assert len(actions) == 3000

    assert np.isclose(episode["track_completion"], float(reference["track_completion"]))

    assert np.isclose(episode["total_reward"], float(reference["total_reward"]))

    assert episode["off_track_events"] == 0

    assert not episode["crashed"]

    assert episode["timed_out"]

    historical_agent = CompactQLearningAgent()

    historical_agent.load("models/q_learning_compact_pilot.npz")

    assert np.array_equal(agent.q_table, historical_agent.q_table)

    recording = {
        "agent": "Compact Tabular Q-Learning",
        "mode": "Training replay",
        "episode": TARGET_EPISODE,
        "track_seed": TRACK_SEED,
        "training_seed": TRAINING_SEED,
        "epsilon": float(episode["epsilon"]),
        "start_interaction": start,
        "end_interaction": end,
        "coverage": float(episode["track_completion"]),
        "reward": float(episode["total_reward"]),
        "off_track_events": int(episode["off_track_events"]),
        "actions": actions,
    }

    with REPLAY_PATH.open("x", encoding="utf-8") as file:

        json.dump(recording, file)

    print("\n===== TRAINING EPISODE CAPTURED =====")

    print("Episode:", TARGET_EPISODE)
    print("Actions:", len(actions))

    print("Coverage:", f"{100 * recording['coverage']:.2f}%")

    print("Reward:", recording["reward"])
    print("Off-track events:", recording["off_track_events"])
    print("Historical Q-table reproduced: True")
    print("Saved to:", REPLAY_PATH)

    return recording


def replay(recording):

    actions = recording["actions"]

    env = RacingEnv(
        track_seed=TRACK_SEED,
        max_episode_steps=3000,
    )

    renderer = None

    try:

        state, info = env.reset()

        renderer = TrainingReplayRenderer(env)

        pygame.display.set_caption("Tabular Q-Learning | Training Episode 38")

        running = True
        paused = False
        finished = False

        index = 0

        action_name = "No action"

        print("\n===== PLAYING TRAINING EPISODE 38 =====")

        while running:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    running = False

                elif event.type == pygame.KEYDOWN:

                    if event.key == pygame.K_ESCAPE:

                        running = False

                    elif event.key == pygame.K_SPACE:

                        paused = not paused

                    elif event.key == pygame.K_r:

                        state, info = env.reset()

                        index = 0
                        paused = False
                        finished = False

                        action_name = "No action"

            if not running:
                break

            if not paused and not finished:

                action = actions[index]

                state, reward, terminated, truncated, info = env.step(action)

                index += 1

                action_name = ACTION_NAMES[action]

                if terminated or truncated or index == len(actions):

                    finished = True

                    print("\n===== REPLAY RESULTS =====")

                    print("Steps:", index)

                    print("Coverage:", f"{100 * info['track_completion']:.2f}%")

                    print("Reward:", info["total_reward"])

                    print("Off-track events:", info["off_track_events"])

                    print("Crashed:", info["crashed"])
                    print("Timed out:", info["timed_out"])
                    print("Valid lap:", info["valid_lap"])

                    assert index == len(actions)

                    assert np.isclose(info["track_completion"], recording["coverage"])

                    assert np.isclose(info["total_reward"], recording["reward"])

                    assert info["off_track_events"] == recording["off_track_events"]

                    assert truncated and not terminated

                    print("Replay verified successfully.")

            renderer.render(
                steps=info.get("steps", 0),
                state=state,
                info=info,
                action_name=action_name,
            )

    finally:

        env.close()

        if renderer is not None:

            renderer.close()


def main():

    if REPLAY_PATH.exists():

        print("Loading recorded training episode...")

        with REPLAY_PATH.open(encoding="utf-8") as file:

            recording = json.load(file)

    else:

        recording = capture_episode()

    assert recording["track_seed"] == TRACK_SEED

    assert recording["episode"] == TARGET_EPISODE

    assert len(recording["actions"]) == 3000

    replay(recording)


if __name__ == "__main__":

    main()
