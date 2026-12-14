"""Visual demonstration of Tabular Q-learning and training replay."""

import argparse
import csv
import json

from pathlib import Path

import numpy as np

from config import ACTION_NAMES, WINDOW_HEIGHT, WINDOW_WIDTH

import pygame

from agents.q_learning import QLearningAgent, discretize_state
from alignment_pilot import AlignmentAgent, CompactAlignmentAgent, V3_OUTPUT
from environment.racing_env import RacingEnv
from environment.renderer import TrackRenderer

ROOT = Path(__file__).resolve().parent

MODEL = ROOT / "models/q_learning_reference_1m.npz"

REPLAY = ROOT / "results/compact_checkpoint_v1/episode38.json"

REFERENCE = ROOT / "results/multi_track/q_learning_final/episodes.csv"

ALIGNMENT = ROOT / "results/q_learning_alignment_v2"


# Dashboard colors
MINT = (84, 245, 180)
WHITE = (247, 252, 250)
MUTED = (187, 211, 202)
DARK = (10, 34, 28)
GOLD = (255, 208, 96)


class Run:
    """Manage frozen evaluation and recorded training playback."""

    def __init__(self, replay, alignment=False, *, v3=False):

        self.replay = replay

        self.alignment = alignment or v3

        if self.alignment:

            self.load_alignment(v3=v3)

            self.env = RacingEnv(track_seed=42, max_episode_steps=3000)

            return

        if replay:

            data = json.loads(REPLAY.read_text(encoding="utf-8"))

            self.actions = data["actions"]

            if (
                data["track_seed"],
                data["episode"],
                len(self.actions),
            ) != (42, 38, 3000):

                raise ValueError("Expected seed 42, episode 38 and 3000 actions")

            self.label = f"Training replay  |  Episode {data['episode']}"

            self.detail = f"Compact table  /  {data['epsilon']:.0%} exploration"

            self.expected = (
                len(self.actions),
                data["coverage"],
                data["reward"],
                data["off_track_events"],
                False,
                True,
                False,
            )

        else:

            self.agent = QLearningAgent()

            self.agent.load(MODEL)

            if self.agent.action_repeat != 1:

                raise ValueError("Expected the one-step reference model")

            self.label = "Frozen model  |  Exploration off"

            self.detail = "1,000,000 training steps"

            with REFERENCE.open(encoding="utf-8-sig", newline="") as file:

                row = next(
                    row for row in csv.DictReader(file) if row["track_seed"] == "42"
                )

            self.expected = (
                int(row["episode_steps"]),
                float(row["track_completion"]),
                float(row["total_reward"]),
                int(row["off_track_events"]),
                row["crashed"] == "True",
                row["timed_out"] == "True",
                row["valid_lap"] == "True",
            )

        self.env = RacingEnv(track_seed=42, max_episode_steps=3000)

    def load_alignment(self, *, v3=False):
        """Load the improved alignment experiment."""

        folder = ROOT / V3_OUTPUT if v3 else ALIGNMENT
        label = "Alignment V3" if v3 else "Alignment"

        if self.replay:

            path = folder / "best_training_replay.json"

            data = json.loads(path.read_text(encoding="utf-8"))

            self.actions = data["actions"]

            assert data["track_seed"] == 42

            assert len(self.actions) == data["episode_steps"]

            self.label = f"Training replay  |  Episode {data['episode']}"

            self.detail = f"{label}  /  {data['epsilon']:.0%} exploration"

            self.expected = (
                data["episode_steps"],
                data["coverage"],
                data["reward"],
                data["off_track_events"],
                data["crashed"],
                data["timed_out"],
                data["valid_lap"],
            )

        else:

            self.agent = CompactAlignmentAgent() if v3 else AlignmentAgent()

            self.agent.load(folder / "best_model.npz")

            assert self.agent.action_repeat == 3

            path = folder / "checkpoint_evaluation.csv"

            with path.open(encoding="utf-8-sig", newline="") as file:

                rows = list(csv.DictReader(file))

            best = max(
                rows,
                key=lambda row: (
                    row["valid_lap"] == "True",
                    float(row["coverage"]),
                    float(row["reward"]),
                ),
            )

            checkpoint = int(best["training_steps"])

            self.label = "Frozen model  |  Exploration off"

            self.detail = f"{label}  /  {checkpoint:,} steps"

            self.expected = (
                int(best["episode_steps"]),
                float(best["coverage"]),
                float(best["reward"]),
                int(best["off_track_events"]),
                best["crashed"] == "True",
                best["timed_out"] == "True",
                best["valid_lap"] == "True",
            )

    def reset(self):
        """Reset the simulation and dashboard statistics."""

        self.state, self.info = self.env.reset()
        self.previous_state = None

        self.index = 0

        self.action = None

        self.values = np.zeros(5)

        self.done = False

    def step(self):
        """Execute one simulation step."""

        if self.replay:

            # Restore the exact recorded training action
            self.action = self.actions[self.index]

            # Count the actions used during playback
            self.values[self.action] += 1

        else:

            # Restore the agent's trained decision interval
            if self.index % self.agent.action_repeat == 0:

                if self.alignment:

                    decision_state = self.agent.transform_state(
                        self.state, self.previous_state
                    )

                else:

                    decision_state = self.state

                # Retrieve the correct Q-table values
                key = discretize_state(decision_state, self.agent.bin_edges)

                self.values = self.agent.q_table[key].copy()

                self.action = self.agent.select_action(decision_state, epsilon=0.0)

                if self.action != int(np.argmax(self.values)):

                    raise RuntimeError("Displayed decision differs from frozen policy")

        # Preserve consecutive physics observations
        self.previous_state = self.state.copy()

        (
            self.state,
            _,
            terminated,
            truncated,
            self.info,
        ) = self.env.step(self.action)

        self.index += 1

        self.done = bool(terminated or truncated)

        if self.done or self.index >= self.expected[0]:

            info = self.info

            actual = (
                self.index,
                info["track_completion"],
                info["total_reward"],
                info["off_track_events"],
                info["crashed"],
                info["timed_out"],
                info["valid_lap"],
            )

            if not self.done or not np.allclose(
                actual, self.expected, rtol=0, atol=1e-7
            ):

                raise RuntimeError(
                    f"Saved results differ: " f"expected {self.expected}, got {actual}"
                )

            print(f"\n===== {self.label.upper()} =====")

            print("Steps:", self.index)

            print("Track coverage:", f"{100 * actual[1]:.2f}%")

            print("Total reward:", actual[2])

            print("Off-track events:", actual[3])

            print("Crashed:", actual[4])

            print("Timed out:", actual[5])

            print("Valid lap:", actual[6])

            print("Results verified successfully.")


class Dashboard(TrackRenderer):
    """Extend the shared renderer with Q-learning telemetry."""

    def __init__(self, run):

        self.run = run

        super().__init__(run.env)

        self.heading = pygame.font.SysFont("Arial", 21, bold=True)

        self.small = pygame.font.SysFont("Arial", 18)

        self.numbers = pygame.font.SysFont("Consolas", 19)

        self.paused = False

        self.rate = 1

    def draw_telemetry(self, state, info, action_name):

        # Preserve the original racing telemetry
        super().draw_telemetry(state, info, action_name)

        run = self.run

        accent = GOLD if run.replay else MINT

        x = WINDOW_WIDTH - self.sidebar_width + 20

        box = pygame.Rect(x, 330, self.sidebar_width - 40, 350)

        pygame.draw.rect(self.screen, DARK, box, border_radius=7)

        pygame.draw.rect(self.screen, accent, box, 1, border_radius=7)

        def line(font, text, y, color=MUTED, right=False):

            image = font.render(text, True, color)

            if right:

                left = box.right - 14 - image.get_width()

            else:

                left = x + 14

            self.screen.blit(image, (left, y))

        # Algorithm information
        line(self.heading, "Tabular Q-Learning", 344, accent)

        line(self.small, run.label, 375, WHITE)

        line(self.small, run.detail, 400)

        # Dashboard column headings
        line(
            self.small,
            "Recorded actions" if run.replay else "Last decision",
            440,
            WHITE,
        )

        line(self.small, "Count" if run.replay else "Q-value", 440, WHITE, True)

        # Display all five available actions
        for i, value in enumerate(run.values):

            y = 472 + 32 * i

            chosen = i == run.action

            if chosen:

                highlight = (49, 69, 48) if run.replay else (21, 77, 58)

                pygame.draw.rect(
                    self.screen,
                    highlight,
                    (x + 7, y - 3, box.width - 14, 28),
                    border_radius=4,
                )

            color = accent if chosen else MUTED

            if run.replay:

                displayed_value = f"{int(value):,}"

            else:

                displayed_value = f"{value:+.5f}"

            line(self.small, ACTION_NAMES[i], y, color)

            line(
                self.numbers,
                displayed_value if run.action is not None else "-",
                y,
                color,
                True,
            )

        # Episode progress
        line(self.small, f"Step {run.index:,} / {run.expected[0]:,}", 641, accent)

        progress = int((box.width - 28) * run.index / run.expected[0])

        pygame.draw.rect(self.screen, (44, 72, 60), (x + 14, 629, box.width - 28, 3))

        pygame.draw.rect(self.screen, accent, (x + 14, 629, progress, 3))

        # Replace manual driving instructions
        if run.done:

            label = "Finished"

        elif self.paused:

            label = "Paused"

        else:

            label = f"{self.rate}x"

        message = (
            f"{label}    |    "
            "Space: Pause / Resume    "
            "F: Speed    "
            "R: Restart    "
            "Esc: Exit"
        )

        footer = self.info_font.render(message, True, WHITE)

        self.screen.fill(
            DARK, (0, WINDOW_HEIGHT - 44, max(700, footer.get_width() + 32), 44)
        )

        self.screen.blit(footer, (16, WINDOW_HEIGHT - 38))


def play(replay, check, alignment=False, *, v3=False):
    """Run the requested demonstration mode."""

    run = Run(replay, alignment, v3=v3)

    screen = None

    try:

        run.reset()

        # Verify the simulation without opening a window
        if check:

            while not run.done:

                run.step()

            return

        screen = Dashboard(run)

        pygame.display.set_caption(f"Tabular Q-Learning | {run.label} | Seed 42")

        while True:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    return

                if event.type != pygame.KEYDOWN:

                    continue

                if event.key == pygame.K_ESCAPE:

                    return

                if event.key == pygame.K_SPACE and not run.done:

                    screen.paused = not screen.paused

                elif event.key == pygame.K_f:

                    screen.rate = 5 if screen.rate == 1 else 1

                elif event.key == pygame.K_r:

                    run.reset()

                    screen.paused = False

                    screen.rate = 1

            # Run normal or accelerated playback
            if not screen.paused and not run.done:

                for _ in range(screen.rate):

                    run.step()

                    if run.done:

                        break

            if run.action is not None:

                name = ACTION_NAMES[run.action]

            else:

                name = "Ready"

            screen.render(
                steps=run.index, state=run.state, info=run.info, action_name=name
            )

    finally:

        run.env.close()

        if screen is not None:

            screen.close()


def main():

    parser = argparse.ArgumentParser(description="Tabular Q-Learning demonstration")
    model = parser.add_mutually_exclusive_group()

    model.add_argument("--v3", action="store_true", help="Use the 25-state model")

    model.add_argument(
        "--alignment", action="store_true", help="Use the improved alignment model"
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--replay", action="store_true", help="Show a recorded training episode"
    )

    mode.add_argument(
        "--check", action="store_true", help="Verify frozen and training results"
    )

    args = parser.parse_args()

    if args.check:

        play(False, True, args.alignment, v3=args.v3)

        play(True, True, args.alignment, v3=args.v3)

    else:

        play(args.replay, False, args.alignment, v3=args.v3)


if __name__ == "__main__":

    main()
