"""Pygame viewer for a JvN29 world.

Controls:
    space        play / pause
    . or right   single step (when paused)
    [ / ]        decrease / increase ticks-per-frame (1,10,100,1000,10000)
    j            jump forward by 1000 ticks
    r            reset to the initial state
    n            new random soup (random mode only)
    p            cycle palette (semantic / raw)
    e            toggle event-overlay view
    l            toggle legend
    g            toggle state glyphs (arrows / digits / diamonds)
    + / -        zoom in / out (keyboard)
    f            fit pattern to window
    mouse drag   pan
    wheel        zoom (at cursor)
    hover        inspect a cell (when paused)
    esc / q      quit
"""

from __future__ import annotations

import os

import numpy as np

from ..palettes import EVENT_COLORS, PALETTES
from ..world import World, random_grid
from . import glyphs
from .camera import Camera
from .inspector import cell_report
from .legend import LEGEND_ROWS

_TPF_STEPS = [1, 10, 100, 1000, 10000]
_HUD_BG = (0, 0, 0)


class Viewer:
    def __init__(
        self,
        world: World,
        initial_grid: np.ndarray,
        width=1400,
        height=560,
        random_spec: dict | None = None,
    ):
        import pygame

        self.pygame = pygame
        self.world = world
        self._initial = initial_grid.copy()
        # if set, `n` re-rolls a fresh soup: {"shape", "weights", "seed"}
        self.random_spec = random_spec
        self.width = width
        self.height = height
        self.palette_name = "semantic"
        self.event_mode = False
        self.show_legend = True
        self.show_glyphs = True
        self.playing = False
        self.tpf_idx = 2  # 100 ticks/frame
        self.dragging = False
        self._drag_last = (0, 0)

        pygame.init()
        pygame.display.set_caption("JvN Visual Lab")
        self.screen = pygame.display.set_mode((width, height))
        self.font = pygame.font.SysFont("monospace", 14)
        self.big = pygame.font.SysFont("monospace", 16, bold=True)
        self.camera = Camera(width, height)
        bb = world.active_bbox()
        self.camera.fit(
            bb.x0 + world.origin[0], bb.y0 + world.origin[1],
            bb.x1 + world.origin[0], bb.y1 + world.origin[1],
        )
        self.clock = pygame.time.Clock()

    # --- rendering ---
    @property
    def ticks_per_frame(self) -> int:
        return _TPF_STEPS[self.tpf_idx]

    def _color_grid(self) -> np.ndarray:
        if self.event_mode:
            return EVENT_COLORS[self.world.event]
        return PALETTES[self.palette_name][self.world.grid]

    def render_world(self) -> None:
        pg = self.pygame
        self.screen.fill((12, 12, 16))
        w = self.world
        h_g, w_g = w.grid.shape
        ox, oy = w.origin
        x0, y0, x1, y1 = self.camera.visible_world_rect()
        gx0 = max(0, int(np.floor(x0 - ox)))
        gy0 = max(0, int(np.floor(y0 - oy)))
        gx1 = min(w_g, int(np.ceil(x1 - ox)) + 1)
        gy1 = min(h_g, int(np.ceil(y1 - oy)) + 1)
        if gx1 <= gx0 or gy1 <= gy0:
            return
        colors = self._color_grid()[gy0:gy1, gx0:gx1]
        surf = pg.surfarray.make_surface(np.ascontiguousarray(colors.transpose(1, 0, 2)))
        sub_w, sub_h = gx1 - gx0, gy1 - gy0
        dest_w = max(1, int(round(sub_w * self.camera.zoom)))
        dest_h = max(1, int(round(sub_h * self.camera.zoom)))
        scaled = pg.transform.scale(surf, (dest_w, dest_h))
        sx, sy = self.camera.world_to_screen(ox + gx0, oy + gy0)
        self.screen.blit(scaled, (int(sx), int(sy)))
        self._draw_glyphs(gx0, gy0, gx1, gy1, sx, sy)

    def _draw_glyphs(self, gx0, gy0, gx1, gy1, sx, sy) -> None:
        """Overlay per-state glyphs on the visible cells when zoomed in enough."""
        if self.event_mode or not self.show_glyphs:
            return
        size = int(round(self.camera.zoom))
        if size < glyphs.MIN_SIZE:
            return
        sub = self.world.grid[gy0:gy1, gx0:gx1]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0 or len(xs) > 8000:  # cap to keep frame time bounded
            return
        pal = PALETTES[self.palette_name]
        z = self.camera.zoom
        for gy, gx in zip(ys.tolist(), xs.tolist()):
            state = int(sub[gy, gx])
            gimg = glyphs.glyph(self.pygame, state, size, pal, self.palette_name)
            if gimg is not None:
                self.screen.blit(gimg, (int(sx + gx * z), int(sy + gy * z)))

    def render_hud(self) -> None:
        pg = self.pygame
        lines = [
            f"tick {self.world.tick:,}",
            f"pop  {self.world.population:,}",
            f"{'PLAY' if self.playing else 'PAUSE'}  {self.ticks_per_frame}/frame",
            f"view {'EVENTS' if self.event_mode else self.palette_name}  zoom {self.camera.zoom:.2f}",
        ]
        pad = 6
        surfs = [self.big.render(t, True, (235, 235, 240)) for t in lines]
        bw = max(s.get_width() for s in surfs) + 2 * pad
        bh = sum(s.get_height() for s in surfs) + 2 * pad
        bg = pg.Surface((bw, bh))
        bg.set_alpha(180)
        bg.fill(_HUD_BG)
        self.screen.blit(bg, (8, 8))
        yy = 8 + pad
        for s in surfs:
            self.screen.blit(s, (8 + pad, yy))
            yy += s.get_height()

    def render_inspector(self, mx: int, my: int) -> None:
        if self.playing:
            return
        wx, wy = self.camera.screen_to_world(mx, my)
        report = cell_report(self.world, int(np.floor(wx)), int(np.floor(wy)))
        if not report:
            return
        pg = self.pygame
        surfs = [self.font.render(t, True, (230, 230, 235)) for t in report]
        pad = 6
        bw = max(s.get_width() for s in surfs) + 2 * pad
        bh = sum(s.get_height() for s in surfs) + 2 * pad
        px = min(mx + 16, self.width - bw - 4)
        py = min(my + 16, self.height - bh - 4)
        bg = pg.Surface((bw, bh))
        bg.set_alpha(210)
        bg.fill((20, 20, 28))
        self.screen.blit(bg, (px, py))
        yy = py + pad
        for s in surfs:
            self.screen.blit(s, (px + pad, yy))
            yy += s.get_height()

    def render_legend(self) -> None:
        if not self.show_legend:
            return
        pg = self.pygame
        pal = PALETTES[self.palette_name]
        chip = 22
        pad = 8
        row_h = chip + 8
        rows = LEGEND_ROWS
        # panel geometry (right side)
        label_w = 150
        max_chips = max(len(states) for _, states in rows)
        panel_w = label_w + max_chips * (chip + 4) + 2 * pad
        title_h = 24
        panel_h = title_h + len(rows) * row_h + 2 * pad
        px = self.width - panel_w - 8
        py = 8
        bg = pg.Surface((panel_w, panel_h))
        bg.set_alpha(205)
        bg.fill((16, 16, 22))
        self.screen.blit(bg, (px, py))
        title = self.big.render("legend  (l to hide)", True, (235, 235, 240))
        self.screen.blit(title, (px + pad, py + 4))
        yy = py + pad + title_h
        for label, states in rows:
            self.screen.blit(self.font.render(label, True, (210, 210, 220)),
                             (px + pad, yy + 4))
            cx = px + pad + label_w
            for st in states:
                pg.draw.rect(self.screen, tuple(int(c) for c in pal[st]),
                             (cx, yy, chip, chip))
                pg.draw.rect(self.screen, (60, 60, 70), (cx, yy, chip, chip), 1)
                gimg = glyphs.glyph(pg, st, chip, pal, self.palette_name)
                if gimg is not None:
                    self.screen.blit(gimg, (cx, yy))
                cx += chip + 4
            yy += row_h

    def render(self) -> None:
        self.render_world()
        self.render_hud()
        self.render_legend()
        mx, my = self.pygame.mouse.get_pos()
        self.render_inspector(mx, my)
        self.pygame.display.flip()

    # --- events ---
    def _reset(self) -> None:
        self.world = World.from_pattern(self._initial, lut=self.world.lut)

    def _reroll(self) -> None:
        """Generate a fresh random soup (random mode only)."""
        if not self.random_spec:
            return
        spec = self.random_spec
        spec["seed"] = None if spec.get("seed") is None else spec["seed"] + 1
        grid = random_grid(spec["shape"], spec.get("weights"), spec.get("seed"))
        self._initial = grid.copy()
        self.world = World.from_pattern(grid, lut=self.world.lut)
        bb = self.world.active_bbox()
        ox, oy = self.world.origin
        self.camera.fit(bb.x0 + ox, bb.y0 + oy, bb.x1 + ox, bb.y1 + oy)

    def handle_event(self, ev) -> bool:
        pg = self.pygame
        if ev.type == pg.QUIT:
            return False
        if ev.type == pg.KEYDOWN:
            if ev.key in (pg.K_ESCAPE, pg.K_q):
                return False
            if ev.key == pg.K_SPACE:
                self.playing = not self.playing
            elif ev.key in (pg.K_PERIOD, pg.K_RIGHT):
                self.world.step()
            elif ev.key == pg.K_LEFTBRACKET:
                self.tpf_idx = max(0, self.tpf_idx - 1)
            elif ev.key == pg.K_RIGHTBRACKET:
                self.tpf_idx = min(len(_TPF_STEPS) - 1, self.tpf_idx + 1)
            elif ev.key == pg.K_j:
                self.world.run(1000)
            elif ev.key == pg.K_r:
                self._reset()
            elif ev.key == pg.K_n:
                self._reroll()
            elif ev.key == pg.K_l:
                self.show_legend = not self.show_legend
            elif ev.key == pg.K_g:
                self.show_glyphs = not self.show_glyphs
            elif ev.key == pg.K_p:
                self.palette_name = "raw" if self.palette_name == "semantic" else "semantic"
            elif ev.key == pg.K_e:
                self.event_mode = not self.event_mode
            elif ev.key in (pg.K_EQUALS, pg.K_PLUS, pg.K_KP_PLUS):
                self.camera.zoom_at(self.width / 2, self.height / 2, 1.25)
            elif ev.key in (pg.K_MINUS, pg.K_KP_MINUS):
                self.camera.zoom_at(self.width / 2, self.height / 2, 1 / 1.25)
            elif ev.key == pg.K_f:
                bb = self.world.active_bbox()
                ox, oy = self.world.origin
                self.camera.fit(bb.x0 + ox, bb.y0 + oy, bb.x1 + ox, bb.y1 + oy)
        elif ev.type == pg.MOUSEBUTTONDOWN:
            if ev.button == 1:
                self.dragging = True
                self._drag_last = ev.pos
            elif ev.button in (4, 5):
                factor = 1.15 if ev.button == 4 else 1 / 1.15
                self.camera.zoom_at(ev.pos[0], ev.pos[1], factor)
        elif ev.type == pg.MOUSEBUTTONUP and ev.button == 1:
            self.dragging = False
        elif ev.type == pg.MOUSEMOTION and self.dragging:
            dx = ev.pos[0] - self._drag_last[0]
            dy = ev.pos[1] - self._drag_last[1]
            self.camera.pan_pixels(dx, dy)
            self._drag_last = ev.pos
        elif ev.type == pg.MOUSEWHEEL:
            mx, my = pg.mouse.get_pos()
            self.camera.zoom_at(mx, my, 1.15 ** ev.y)
        return True

    def run(self) -> None:
        running = True
        while running:
            for ev in self.pygame.event.get():
                running = self.handle_event(ev)
                if not running:
                    break
            if self.playing:
                # record events only for the final step of the batch (what we display)
                n = self.ticks_per_frame
                if n > 1:
                    self.world.run(n - 1)
                self.world.step()
            self.render()
            self.clock.tick(60)
        self.pygame.quit()


def launch(
    pattern_path: str | None = None,
    headless_frames: int = 0,
    save_png: str | None = None,
    random_spec: dict | None = None,
):
    """Launch the viewer.

    Provide either ``pattern_path`` (an RLE to load) or ``random_spec``
    ({"shape", "weights", "seed"}) for a random soup. If ``headless_frames`` > 0, render
    that many frames off-screen (SDL dummy driver) and return the final screenshot as an
    RGB array (for smoke tests). If ``save_png`` is given, the final frame is saved."""
    from .. import rle
    from ..lut import load_lut

    if headless_frames > 0:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    lut = load_lut()
    if random_spec is not None:
        grid = random_grid(
            random_spec["shape"], random_spec.get("weights"), random_spec.get("seed")
        )
    else:
        grid = rle.read_file(pattern_path).grid
    world = World.from_pattern(grid, lut=lut)
    viewer = Viewer(world, grid, random_spec=random_spec)

    if headless_frames > 0:
        import pygame

        viewer.playing = True
        for _ in range(headless_frames):
            if viewer.ticks_per_frame > 1:
                viewer.world.run(viewer.ticks_per_frame - 1)
            viewer.world.step()
            viewer.render()
        if save_png:
            pygame.image.save(viewer.screen, save_png)
        arr = pygame.surfarray.array3d(viewer.screen).transpose(1, 0, 2)
        pygame.quit()
        return arr

    viewer.run()
    return None
