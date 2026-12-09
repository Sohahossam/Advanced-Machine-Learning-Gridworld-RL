"""Interactive Pygame GUI for Coin Maze RL agent comparison and gameplay."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any
import numpy as np
import pygame

from agents.policy_loader import load_policy
from environment.coin_maze import CoinMazeEnv
from environment.state_encoder import decode
from environment.transition_model import ACTION_NAMES, N_ACTIONS

from .policy_heatmap import format_action_probabilities
from .renderer import MazeRenderer

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT_DIR / "configs"
MODELS_DIR = ROOT_DIR / "models"

ALGORITHMS = [
    ("value_iteration", "Value Iteration"),
    ("q_learning", "Q-learning"),
    ("reinforce", "REINFORCE"),
    ("random", "Random Baseline"),
    ("human", "Human (Arrow Keys)"),
]
ENVIRONMENTS = ["original", "unseen_starts", "stochastic", "modified_rewards"]
SEEDS = [42, 123, 256, 512, 1024]

WINDOW_W = 1040
WINDOW_H = 660
BG_COLOR = (20, 25, 35)
PANEL_COLOR = (28, 34, 48)
BORDER_COLOR = (62, 74, 98)
TEXT_COLOR = (235, 240, 248)
MUTED_COLOR = (158, 170, 192)
ACCENT_COLOR = (56, 139, 253)
BTN_COLOR = (45, 55, 76)
BTN_ACTIVE = (36, 110, 215)


class Button:
    def __init__(self, rect: pygame.Rect, label: str, tag: Any) -> None:
        self.rect = rect
        self.label = label
        self.tag = tag

    def draw(self, surface: pygame.Surface, font: pygame.font.Font, active: bool = False) -> None:
        color = BTN_ACTIVE if active else BTN_COLOR
        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, BORDER_COLOR, self.rect, 1, border_radius=6)
        txt = font.render(self.label, True, TEXT_COLOR)
        surface.blit(txt, txt.get_rect(center=self.rect.center))


class CoinMazeGUI:
    """Interactive Pygame application for inspecting trained RL agents on Coin Maze."""

    def __init__(
        self,
        *,
        initial_algo: str = "value_iteration",
        initial_env: str = "original",
        initial_seed: int = 42,
        show_overlay: bool = True,
    ) -> None:
        pygame.init()
        pygame.display.set_caption("AIE322 Coin Maze RL Visualizer")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.SysFont("arial", 22, bold=True)
        self.font_section = pygame.font.SysFont("arial", 15, bold=True)
        self.font_body = pygame.font.SysFont("arial", 14)
        self.font_small = pygame.font.SysFont("arial", 12)

        self.renderer = MazeRenderer(board_px=540)
        self.algo = initial_algo
        self.env_name = initial_env
        self.seed = initial_seed
        self.show_overlay = show_overlay
        self.playing = False
        self.steps_per_sec = 4
        self.rng = np.random.default_rng(self.seed)

        self.agent = None
        self.env: CoinMazeEnv | None = None
        self.state_idx = 0
        self.done = False
        self.total_reward = 0.0
        self.last_info: dict[str, Any] = {}
        self.trajectory: list[tuple[int, int]] = []

        self._build_controls()
        self._load_agent_and_reset()

    def _build_controls(self) -> None:
        px = 590
        self.algo_buttons: list[Button] = []
        y = 66
        for idx, (key, label) in enumerate(ALGORITHMS):
            col = idx % 2
            row = idx // 2
            w = 200 if idx < 4 else 410
            rect = pygame.Rect(px + col * 210, y + row * 34, w, 28)
            self.algo_buttons.append(Button(rect, label, key))

        self.env_buttons: list[Button] = []
        y = 196
        for idx, env_key in enumerate(ENVIRONMENTS):
            col = idx % 2
            row = idx // 2
            rect = pygame.Rect(px + col * 210, y + row * 34, 200, 28)
            self.env_buttons.append(Button(rect, env_key.replace("_", " ").title(), env_key))

        self.seed_buttons: list[Button] = []
        y = 290
        for idx, seed in enumerate(SEEDS):
            rect = pygame.Rect(px + idx * 83, y, 76, 26)
            self.seed_buttons.append(Button(rect, str(seed), seed))

        y = 342
        self.control_buttons = [
            Button(pygame.Rect(px, y, 96, 32), "Play / Pause", "toggle_play"),
            Button(pygame.Rect(px + 104, y, 76, 32), "Step", "step"),
            Button(pygame.Rect(px + 188, y, 76, 32), "Reset", "reset"),
            Button(pygame.Rect(px + 272, y, 138, 32), "Overlay: ON", "toggle_overlay"),
        ]
        self.speed_buttons = [
            Button(pygame.Rect(px, 384, 96, 26), "Speed -", "slower"),
            Button(pygame.Rect(px + 104, 384, 96, 26), "Speed +", "faster"),
        ]

    def _load_agent_and_reset(self) -> None:
        if self.algo in ("random", "human"):
            self.agent = None
        else:
            model_path = MODELS_DIR / self.algo / f"seed_{self.seed}.npz"
            if model_path.exists():
                self.agent = load_policy(model_path)
            else:
                self.agent = None
        self._reset_episode()

    def _reset_episode(self) -> None:
        cfg_path = CONFIGS_DIR / f"{self.env_name}.json"
        self.env = CoinMazeEnv.from_config(cfg_path, seed=self.seed)
        self.state_idx = self.env.reset(seed=self.seed)
        r, c, _, _ = decode(self.state_idx)
        self.trajectory = [(r, c)]
        self.done = False
        self.total_reward = 0.0
        self.last_info = {"coins": 0, "success": False, "collision": False, "timeout": False}

    def step_once(self, manual_action: int | None = None) -> None:
        if self.done or self.env is None:
            return
        if manual_action is not None:
            action = manual_action
        elif self.algo == "human":
            return
        elif self.agent is not None:
            action = int(self.agent.select_action(self.state_idx, explore=False))
        else:
            action = int(self.rng.integers(N_ACTIONS))

        next_state, reward, done, info = self.env.step(action)
        self.state_idx = next_state
        self.total_reward += reward
        self.done = done
        self.last_info = info
        r, c, _, _ = decode(self.state_idx)
        self.trajectory.append((r, c))
        if done:
            self.playing = False

    def handle_click(self, pos: tuple[int, int]) -> None:
        for btn in self.algo_buttons:
            if btn.rect.collidepoint(pos):
                self.algo = btn.tag
                self.playing = False
                self._load_agent_and_reset()
                return
        for btn in self.env_buttons:
            if btn.rect.collidepoint(pos):
                self.env_name = btn.tag
                self.playing = False
                self._reset_episode()
                return
        for btn in self.seed_buttons:
            if btn.rect.collidepoint(pos):
                self.seed = int(btn.tag)
                self.playing = False
                self._load_agent_and_reset()
                return
        for btn in self.control_buttons:
            if btn.rect.collidepoint(pos):
                if btn.tag == "toggle_play":
                    if self.done:
                        self._reset_episode()
                    self.playing = not self.playing
                elif btn.tag == "step":
                    self.playing = False
                    self.step_once()
                elif btn.tag == "reset":
                    self.playing = False
                    self._reset_episode()
                elif btn.tag == "toggle_overlay":
                    self.show_overlay = not self.show_overlay
                return
        for btn in self.speed_buttons:
            if btn.rect.collidepoint(pos):
                if btn.tag == "slower":
                    self.steps_per_sec = max(1, self.steps_per_sec - 1)
                elif btn.tag == "faster":
                    self.steps_per_sec = min(20, self.steps_per_sec + 1)
                return

    def render_frame(self) -> None:
        self.screen.fill(BG_COLOR)

        # Header
        title = self.font_title.render("6x6 Coin Maze — RL Policy Visualizer", True, TEXT_COLOR)
        self.screen.blit(title, (24, 18))

        # Board panel
        board_rect = pygame.Rect(20, 56, 548, 548)
        pygame.draw.rect(self.screen, PANEL_COLOR, board_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_COLOR, board_rect, 1, border_radius=8)
        if self.env is not None and self.env.state is not None:
            self.renderer.draw_board(
                self.screen,
                (24, 60),
                self.env.state,
                trajectory=self.trajectory,
                agent=self.agent,
                show_policy_overlay=self.show_overlay,
            )

        # Bottom legend
        legend = self.font_small.render(
            "Controls: Space=Play/Pause | N=Step | R=Reset | O=Overlay | Arrows=Human Move",
            True,
            MUTED_COLOR,
        )
        self.screen.blit(legend, (24, 618))

        # Right side control & telemetry panel
        panel = pygame.Rect(580, 32, 438, 604)
        pygame.draw.rect(self.screen, PANEL_COLOR, panel, border_radius=10)
        pygame.draw.rect(self.screen, BORDER_COLOR, panel, 1, border_radius=10)

        self.screen.blit(self.font_section.render("Algorithm", True, MUTED_COLOR), (590, 42))
        for btn in self.algo_buttons:
            btn.draw(self.screen, self.font_small, active=(btn.tag == self.algo))

        self.screen.blit(self.font_section.render("Environment Variant", True, MUTED_COLOR), (590, 172))
        for btn in self.env_buttons:
            btn.draw(self.screen, self.font_small, active=(btn.tag == self.env_name))

        self.screen.blit(self.font_section.render("Training Seed", True, MUTED_COLOR), (590, 266))
        for btn in self.seed_buttons:
            btn.draw(self.screen, self.font_small, active=(btn.tag == self.seed))

        for btn in self.control_buttons:
            if btn.tag == "toggle_overlay":
                btn.label = f"Overlay: {'ON' if self.show_overlay else 'OFF'}"
            btn.draw(self.screen, self.font_small, active=(btn.tag == "toggle_play" and self.playing))
        for btn in self.speed_buttons:
            btn.draw(self.screen, self.font_small)
        spd_txt = self.font_small.render(f"Speed: {self.steps_per_sec} step/s", True, MUTED_COLOR)
        self.screen.blit(spd_txt, (805, 390))

        # Telemetry box
        tele_rect = pygame.Rect(590, 424, 412, 198)
        pygame.draw.rect(self.screen, (22, 27, 38), tele_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_COLOR, tele_rect, 1, border_radius=8)

        r, c, phase, mask = decode(self.state_idx)
        outcome = "ACTIVE"
        out_color = ACCENT_COLOR
        if self.done:
            if self.last_info.get("success"):
                outcome, out_color = "GOAL REACHED!", (63, 185, 80)
            elif self.last_info.get("collision"):
                outcome, out_color = "COLLISION!", (248, 81, 73)
            else:
                outcome, out_color = "TIMEOUT", (210, 153, 34)

        steps_val = self.env.steps if self.env else 0
        coins_val = self.last_info.get("coins", 0)
        lines = [
            (f"Status: {outcome}", out_color),
            (f"State: pos=({r},{c})  phase={phase}  mask={mask:03b}  idx={self.state_idx}", TEXT_COLOR),
            (f"Step: {steps_val}   Coins: {coins_val}/3   Reward: {self.total_reward:.1f}", TEXT_COLOR),
        ]
        for idx, (text, color) in enumerate(lines):
            self.screen.blit(self.font_body.render(text, True, color), (604, 436 + idx * 22))

        if self.agent is not None:
            v_val = self.agent.state_value(self.state_idx)
            self.screen.blit(
                self.font_small.render(f"Estimated V(s) = {v_val:.2f} | Action Probabilities:", True, MUTED_COLOR),
                (604, 508),
            )
            probs = format_action_probabilities(self.agent, self.state_idx)
            for idx, (aname, prob) in enumerate(probs):
                y_bar = 530 + idx * 21
                self.screen.blit(self.font_small.render(f"{aname:<5}", True, TEXT_COLOR), (604, y_bar))
                bar_bg = pygame.Rect(658, y_bar + 2, 260, 12)
                pygame.draw.rect(self.screen, (42, 49, 66), bar_bg, border_radius=4)
                fill_w = int(260 * np.clip(prob, 0.0, 1.0))
                if fill_w > 0:
                    pygame.draw.rect(self.screen, ACCENT_COLOR, (658, y_bar + 2, fill_w, 12), border_radius=4)
                self.screen.blit(self.font_small.render(f"{prob*100:5.1f}%", True, MUTED_COLOR), (928, y_bar))
        else:
            msg = "No saved model loaded (Random/Human mode)"
            self.screen.blit(self.font_small.render(msg, True, MUTED_COLOR), (604, 524))

        pygame.display.flip()

    def save_screenshot(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.render_frame()
        pygame.image.save(self.screen, str(out))

    def run(self) -> None:
        running = True
        accum_ms = 0
        while running:
            dt = self.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.playing = not self.playing
                    elif event.key == pygame.K_n:
                        self.playing = False
                        self.step_once()
                    elif event.key == pygame.K_r:
                        self.playing = False
                        self._reset_episode()
                    elif event.key == pygame.K_o:
                        self.show_overlay = not self.show_overlay
                    elif self.algo == "human":
                        key_map = {
                            pygame.K_UP: 0,
                            pygame.K_DOWN: 1,
                            pygame.K_LEFT: 2,
                            pygame.K_RIGHT: 3,
                        }
                        if event.key in key_map:
                            self.step_once(manual_action=key_map[event.key])

            if self.playing and not self.done:
                accum_ms += dt
                interval_ms = max(40, int(1000 / self.steps_per_sec))
                if accum_ms >= interval_ms:
                    accum_ms = 0
                    self.step_once()

            self.render_frame()
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Coin Maze RL Pygame GUI.")
    parser.add_argument("--algo", default="value_iteration", choices=[a[0] for a in ALGORITHMS])
    parser.add_argument("--env", default="original", choices=ENVIRONMENTS)
    parser.add_argument("--seed", type=int, default=42, choices=SEEDS)
    parser.add_argument("--steps", type=int, default=0, help="Advance N steps before screenshot")
    parser.add_argument("--screenshot", default=None, help="Save screenshot headlessly and exit")
    args = parser.parse_args()

    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    gui = CoinMazeGUI(initial_algo=args.algo, initial_env=args.env, initial_seed=args.seed)
    if args.screenshot:
        for _ in range(args.steps):
            gui.step_once()
        gui.save_screenshot(args.screenshot)
        pygame.quit()
        print(f"Saved screenshot to {args.screenshot}")
    else:
        gui.run()


if __name__ == "__main__":
    main()
