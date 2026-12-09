"""Pygame board renderer for the 6x6 Coin Maze environment."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence
import numpy as np
import pygame

from environment.state_encoder import COIN_BIT, N
from environment.transition_model import GOAL, OBS_AT, PATROLS, WALLS

from .policy_heatmap import extract_grid_values_and_policy, value_to_rgb

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

BG_CELL_EVEN = (34, 41, 56)
BG_CELL_ODD = (40, 48, 66)
GRID_LINE = (58, 68, 92)
WALL_COLOR = (74, 80, 96)
WALL_BORDER = (110, 118, 138)
GOAL_COLOR = (46, 160, 67)
TRAIL_COLOR = (88, 166, 255)
PATROL_LINE = (229, 83, 75)


class MazeRenderer:
    """Renders the 6x6 Coin Maze grid, sprites, trails, and policy overlays."""

    def __init__(self, board_px: int = 540) -> None:
        self.board_px = board_px
        self.cell_px = board_px // N
        self.sprites = self._load_sprites()

    def _load_sprites(self) -> dict[str, pygame.Surface | None]:
        loaded: dict[str, pygame.Surface | None] = {}
        target = int(self.cell_px * 0.72)
        for name in ("robot", "enemy", "coin", "goal"):
            path = ASSETS_DIR / f"{name}.png"
            if path.exists():
                try:
                    surf = pygame.image.load(str(path))
                    if pygame.display.get_surface() is not None:
                        surf = surf.convert_alpha()
                    loaded[name] = pygame.transform.smoothscale(surf, (target, target))
                    continue
                except pygame.error:
                    pass
            loaded[name] = None
        return loaded

    def draw_board(
        self,
        surface: pygame.Surface,
        origin: tuple[int, int],
        state: tuple[int, int, int, int],
        *,
        trajectory: Sequence[tuple[int, int]] = (),
        agent=None,
        show_policy_overlay: bool = False,
    ) -> None:
        ox, oy = origin
        r, c, phase, mask = state
        cs = self.cell_px

        values = policy = None
        vmin = vmax = 0.0
        if show_policy_overlay and agent is not None:
            values, policy = extract_grid_values_and_policy(agent, phase=phase, mask=mask)
            finite = values[np.isfinite(values)]
            if finite.size > 0:
                vmin, vmax = float(np.min(finite)), float(np.max(finite))

        # 1. Grid cells + optional value heatmap tint
        for row in range(N):
            for col in range(N):
                rect = pygame.Rect(ox + col * cs, oy + row * cs, cs, cs)
                if (row, col) in WALLS:
                    pygame.draw.rect(surface, WALL_COLOR, rect)
                    pygame.draw.rect(surface, WALL_BORDER, rect.inflate(-10, -10), 2, border_radius=6)
                else:
                    base_col = BG_CELL_EVEN if (row + col) % 2 == 0 else BG_CELL_ODD
                    if show_policy_overlay and values is not None and np.isfinite(values[row, col]):
                        base_col = value_to_rgb(float(values[row, col]), vmin, vmax)
                    pygame.draw.rect(surface, base_col, rect)
                pygame.draw.rect(surface, GRID_LINE, rect, 1)

        # 2. Patrol path lines
        for path in PATROLS:
            pts = [(ox + pc * cs + cs // 2, oy + pr * cs + cs // 2) for pr, pc in path]
            pygame.draw.lines(surface, PATROL_LINE, False, pts, 2)

        # 3. Goal cell
        gr, gc = GOAL
        goal_rect = pygame.Rect(ox + gc * cs, oy + gr * cs, cs, cs)
        pygame.draw.rect(surface, GOAL_COLOR, goal_rect.inflate(-6, -6), border_radius=10)
        self._blit_or_fallback(surface, "goal", ox + gc * cs + cs // 2, oy + gr * cs + cs // 2, (255, 255, 255))

        # 4. Coins
        for (cr, cc), bit in COIN_BIT.items():
            if not (mask >> bit) & 1:
                self._blit_or_fallback(
                    surface,
                    "coin",
                    ox + cc * cs + cs // 2,
                    oy + cr * cs + cs // 2,
                    (255, 193, 7),
                )

        # 5. Policy arrows overlay
        if show_policy_overlay and policy is not None:
            for row in range(N):
                for col in range(N):
                    if (row, col) in WALLS or (row, col) == GOAL:
                        continue
                    act = int(policy[row, col])
                    self._draw_arrow(
                        surface,
                        ox + col * cs + cs // 2,
                        oy + row * cs + cs // 2,
                        act,
                        cs // 4,
                    )

        # 6. Trajectory breadcrumbs
        if len(trajectory) >= 2:
            pts = [(ox + tc * cs + cs // 2, oy + tr * cs + cs // 2) for tr, tc in trajectory]
            pygame.draw.lines(surface, TRAIL_COLOR, False, pts, 3)
            for pt in pts[:-1]:
                pygame.draw.circle(surface, TRAIL_COLOR, pt, 4)

        # 7. Moving obstacles
        for orow, ocol in OBS_AT[phase]:
            self._blit_or_fallback(
                surface,
                "enemy",
                ox + ocol * cs + cs // 2,
                oy + orow * cs + cs // 2,
                (229, 57, 53),
            )

        # 8. Agent robot
        self._blit_or_fallback(
            surface,
            "robot",
            ox + c * cs + cs // 2,
            oy + r * cs + cs // 2,
            (30, 136, 229),
        )

    def _blit_or_fallback(
        self,
        surface: pygame.Surface,
        key: str,
        cx: int,
        cy: int,
        fallback_color: tuple[int, int, int],
    ) -> None:
        sprite = self.sprites.get(key)
        if sprite is not None:
            rect = sprite.get_rect(center=(cx, cy))
            surface.blit(sprite, rect)
            return
        radius = int(self.cell_px * 0.28)
        pygame.draw.circle(surface, fallback_color, (cx, cy), radius)

    @staticmethod
    def _draw_arrow(
        surface: pygame.Surface,
        cx: int,
        cy: int,
        action: int,
        length: int,
    ) -> None:
        dirs = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
        dx, dy = dirs.get(action, (0, 0))
        end_x = cx + dx * length
        end_y = cy + dy * length
        start_x = cx - dx * (length // 2)
        start_y = cy - dy * (length // 2)
        color = (240, 246, 252)
        pygame.draw.line(surface, color, (start_x, start_y), (end_x, end_y), 2)
        angle = math.atan2(dy, dx)
        head_len = max(6, length // 2)
        for offset in (2.5, -2.5):
            hx = end_x - head_len * math.cos(angle + offset * 0.35)
            hy = end_y - head_len * math.sin(angle + offset * 0.35)
            pygame.draw.line(surface, color, (end_x, end_y), (int(hx), int(hy)), 2)
