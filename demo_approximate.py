# Live frozen approximate Q-learning on training track 42. No model updates.
import argparse
from pathlib import Path

from config import ACTION_NAMES, WINDOW_HEIGHT, WINDOW_WIDTH
import pygame
from agents.approximate_q_learning import ApproximateQLearningAgent
from environment.racing_env import RacingEnv
from environment.renderer import TrackRenderer

PILOT = Path(__file__).resolve().parent / "tests/fixtures/approximate_v4_pilot.npy"
MINT = (84, 245, 180)
WHITE = (247, 252, 250)
MUTED = (187, 211, 202)
DARK = (10, 34, 28)


class DecisionRenderer(TrackRenderer):
    def __init__(self, env):
        super().__init__(env)
        self.heading = pygame.font.SysFont("Arial", 21, bold=True)
        self.small = pygame.font.SysFont("Arial", 18)
        self.numbers = pygame.font.SysFont("Consolas", 19)
        self.paused = False
        self.rate = 1
        self.decision = None

    def draw_telemetry(self, state, info, action_name):
        super().draw_telemetry(state, info, action_name)
        x = WINDOW_WIDTH - self.sidebar_width + 20
        panel = pygame.Rect(x, 330, self.sidebar_width - 40, 318)
        pygame.draw.rect(self.screen, DARK, panel, border_radius=7)
        pygame.draw.rect(self.screen, (39, 135, 104), panel, 1, border_radius=7)

        def line(font, text, y, color=MUTED, right=False):
            image = font.render(text, True, color)
            left = panel.right - 14 - image.get_width() if right else x + 14
            self.screen.blit(image, (left, y))

        line(self.heading, "Approximate Q-Learning", 344, MINT)
        line(self.small, "Frozen model  |  Exploration off", 375)
        line(self.small, "Last decision", 418, WHITE)
        line(self.small, "Q-value", 418, WHITE, True)
        if self.decision is not None:
            values, action = self.decision
            for i, value in enumerate(values):
                y = 449 + 32 * i
                chosen = i == action
                if chosen:
                    pygame.draw.rect(self.screen, (21, 77, 58),
                                     (x + 7, y - 3, panel.width - 14, 28), border_radius=4)
                color = MINT if chosen else MUTED
                line(self.small, ACTION_NAMES[i], y, color)
                line(self.numbers, f"{value:+.5f}", y, color, True)
        line(self.small, "Highest value selected", 614, MINT)
        label = "Paused" if self.paused else f"{self.rate}x"
        controls = f"{label}    |    Space: Pause / resume    F: Speed    R: Restart    Esc: Exit"
        footer = self.info_font.render(controls, True, WHITE)
        pygame.draw.rect(self.screen, DARK, (0, WINDOW_HEIGHT - 44,
                                             max(700, footer.get_width() + 32), 44))
        self.screen.blit(footer, (16, WINDOW_HEIGHT - 38))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PILOT)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Missing weights: {args.model}")
    agent = ApproximateQLearningAgent()
    agent.load(args.model)
    print("Loaded", args.model)
    env = RacingEnv(track_seed=42, max_episode_steps=3000)
    renderer = None
    try:
        state, info = env.reset()
        renderer = DecisionRenderer(env)
        pygame.display.set_caption(f"Approximate Q-Learning | {args.model.name} | Seed 42")
        finished = False
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE and not finished:
                    renderer.paused = not renderer.paused
                elif event.key == pygame.K_f:
                    renderer.rate = 5 if renderer.rate == 1 else 1
                elif event.key == pygame.K_r:
                    state, info = env.reset()
                    renderer.decision = None
                    renderer.paused = finished = False
                    renderer.rate = 1
            if not finished and not renderer.paused:
                for _ in range(renderer.rate):
                    values = agent.get_q_values(state)
                    action = agent.select_action(state, epsilon=0.0)
                    renderer.decision = (values, action)
                    state, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        finished = True
                        print(f"Steps {info['steps']} | Coverage {info['track_completion']:.2%} "
                              f"| Reward {info['total_reward']:+.4f} | Valid lap {info['valid_lap']} "
                              f"| Crashed {info['crashed']} | Timeout {info['timed_out']}")
                        break
            name = ACTION_NAMES[renderer.decision[1]] if renderer.decision else "Ready"
            renderer.render(steps=info["steps"], state=state, info=info, action_name=name)
    finally:
        env.close()
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    main()