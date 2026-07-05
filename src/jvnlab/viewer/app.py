"""Pygame viewer for a JvN29 world.

Controls:
    space        play / pause
    . or right   single step (when paused)
    [ / ]        decrease / increase ticks-per-frame (1,10,100,1000,10000)
    j            jump forward by 1000 ticks
    r            reset to the initial state
    n            new random soup (random mode only)
    i            toggle edge injector (pump a state in from an edge)
    k            cycle injected state (inward special/ordinary, then others)
    9 / 0        injector period down / up (pulse every N ticks)
    m            toggle random mutation (shake the system up)
    x            toggle spontaneous excitation ("electron" noise on excitable cells)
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

from ..metrics import MetricsTracker
from ..palettes import EVENT_COLORS, PALETTES
from ..states import EXCITE_MAP, NAMES
from ..world import World, random_grid
from . import glyphs
from .camera import Camera
from .inspector import cell_report
from .legend import LEGEND_ROWS
from .metrics_window import MetricsWindow

_TPF_STEPS = [1, 10, 100, 1000, 10000]
_HUD_BG = (0, 0, 0)

# Which way "into the grid" points for each edge (E=0,N=1,W=2,S=3, matches DIRMASK).
_INWARD_DIR = {"left": 0, "right": 2, "top": 3, "bottom": 1}
_EDGE_ORDER = ["left", "right", "top", "bottom"]


def inward_state(edge: str, family: str = "special") -> int:
    """Excited transmission state pointing into the grid from ``edge``.
    family 'special' -> states 21..24, 'ordinary' -> 13..16."""
    base = 21 if family == "special" else 13
    return base + _INWARD_DIR[edge]


# sentinel for inject_state: draw each injected cell randomly from inject_pool
RANDOM_INJECT = -1
# default random pool: the 8 ordinary transmission states, all 4 directions,
# quiescent (9..12) and excited (13..16) -- "NWES arrows + NWES excited".
DEFAULT_INJECT_POOL = list(range(9, 17))


class Viewer:
    def __init__(
        self,
        world: World,
        initial_grid: np.ndarray,
        width=1400,
        height=560,
        random_spec: dict | None = None,
        inject_edge: str | None = None,
        inject_state: int | None = None,
        inject_period: int = 3,
        inject_pool: list[int] | None = None,
        inject_weights: list[float] | None = None,
        mutation_rate: float = 0.0,
        mutation_pool: list[int] | None = None,
        mutation_weights: list[float] | None = None,
        excite_rate: float = 0.0,
        excite_pool: list[int] | None = None,
        excite_weights: list[float] | None = None,
        bounded: bool = False,
        metrics_enabled: bool = False,
        metrics_every: int = 50,
        recorder=None,
    ):
        import pygame

        self.pygame = pygame
        self.world = world
        self._initial = initial_grid.copy()
        self.bounded = bounded
        # experiment recorder (jvnlab.recorder.Recorder): needs metrics samples, so a
        # tracker always runs when recording, even without the live metrics window
        self.recorder = recorder
        # real-time complexity metrics (brotli ratio + state frequencies) in a 2nd window
        self.metrics_enabled = metrics_enabled
        self.tracker = (
            MetricsTracker(every=metrics_every)
            if (metrics_enabled or recorder is not None) else None
        )
        self.metrics_window = None  # created after pygame.init() below
        # if set, `n` re-rolls a fresh soup: {"shape", "weights", "seed"}
        self.random_spec = random_spec
        # edge injector: pump a pulse train of a state into one edge every N ticks.
        # inject_state == RANDOM_INJECT (-1) draws each cell from inject_pool.
        self.inject_on = inject_edge is not None
        self.inject_edge = inject_edge or "left"
        self.inject_period = max(1, inject_period)
        self.inject_state = (
            inject_state if inject_state is not None else inward_state(self.inject_edge)
        )
        self.inject_pool = inject_pool or DEFAULT_INJECT_POOL
        self.inject_weights = None
        if inject_weights is not None:
            wv = np.asarray(inject_weights, dtype=float)
            self.inject_weights = wv / wv.sum()
        self._inject_cells = None
        self._inject_rng = np.random.default_rng()
        # random mutation: flip each cell to a random state with this per-tick probability
        self.mutation_rate = mutation_rate
        self.mutation_on = mutation_rate > 0
        self.mutation_pool = np.array(
            mutation_pool if mutation_pool else list(range(29)), dtype=np.uint8
        )
        self.mutation_weights = None
        if mutation_weights is not None:
            mw = np.asarray(mutation_weights, dtype=float)
            self.mutation_weights = mw / mw.sum()
        self._mut_rng = np.random.default_rng()
        # spontaneous excitation ("electron" noise): quiescent excitable cells fire in
        # place via EXCITE_MAP. Per-state per-tick probability = rate * weight.
        self.excite_rate = excite_rate
        self.excite_on = excite_rate > 0
        self.excite_pool = list(excite_pool) if excite_pool else sorted(EXCITE_MAP)
        self.excite_weights = list(excite_weights) if excite_weights else None
        self._excite_p = self._build_excite_p()
        self._excite_map = np.arange(29, dtype=np.uint8)
        for src, dst in EXCITE_MAP.items():
            self._excite_map[src] = dst
        self._exc_rng = np.random.default_rng()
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
        if self.inject_on:
            self._recompute_inject_cells()
        if self.tracker is not None:
            if self.metrics_enabled:
                self.metrics_window = MetricsWindow(pygame)
            self.tracker.sample(self.world)  # seed with tick 0
        if self.recorder is not None:
            self.recorder.start(self.world)
            self._log_last_sample()

    def _log_last_sample(self) -> None:
        """Mirror the tracker's newest sample into the recorder's metrics.csv."""
        if self.recorder is not None and self.tracker is not None and self.tracker.ticks:
            self.recorder.log_metrics(
                self.tracker.ticks[-1], self.tracker.ratios[-1], self.tracker.freqs[-1]
            )

    def _sample_metrics(self) -> None:
        if self.tracker is not None and self.tracker.maybe_sample(self.world):
            self._log_last_sample()

    # --- edge injector ---
    def _recompute_inject_cells(self) -> None:
        """Fix the injection line at the current active-region edge (world coords), so it
        stays put as the grid auto-grows."""
        bb = self.world.active_bbox()
        if bb.empty:
            self._inject_cells = None
            return
        ox, oy = self.world.origin
        x0, y0, x1, y1 = bb.x0 + ox, bb.y0 + oy, bb.x1 + ox, bb.y1 + oy
        e = self.inject_edge
        if e in ("left", "right"):
            xs = np.full(y1 - y0 + 1, x0 if e == "left" else x1)
            ys = np.arange(y0, y1 + 1)
        else:
            xs = np.arange(x0, x1 + 1)
            ys = np.full(x1 - x0 + 1, y0 if e == "top" else y1)
        self._inject_cells = np.stack([xs, ys], axis=1)

    def _inject(self) -> None:
        if self._inject_cells is None:
            return
        ox, oy = self.world.origin
        g = self.world.grid
        h, w = g.shape
        xs = self._inject_cells[:, 0] - ox
        ys = self._inject_cells[:, 1] - oy
        m = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        yi, xi = ys[m], xs[m]
        if self.inject_state == RANDOM_INJECT:
            g[yi, xi] = self._inject_rng.choice(
                self.inject_pool, size=len(xi), p=self.inject_weights
            )
        else:
            g[yi, xi] = self.inject_state

    def _mutate(self) -> None:
        """Flip cells to a random state with probability ``mutation_rate`` each tick,
        within the active bounding box so it shakes existing structure rather than
        seeding noise across the empty plane."""
        if not (self.mutation_on and self.mutation_rate > 0):
            return
        bb = self.world.active_bbox()
        if bb.empty:
            return
        # mutate strictly within the current active box: flips existing structure without
        # seeding isolated noise in the empty margin (which would grow the grid forever).
        sub = self.world.grid[bb.y0 : bb.y1 + 1, bb.x0 : bb.x1 + 1]  # view
        mask = self._mut_rng.random(sub.shape) < self.mutation_rate
        k = int(mask.sum())
        if k:
            sub[mask] = self._mut_rng.choice(
                self.mutation_pool, size=k, p=self.mutation_weights
            )

    def _build_excite_p(self) -> np.ndarray:
        """Per-state per-tick excitation probability vector (length 29): rate * weight
        for each enabled excitable state, 0 elsewhere."""
        p = np.zeros(29)
        ws = self.excite_weights or [1.0] * len(self.excite_pool)
        for s, w in zip(self.excite_pool, ws):
            p[s] = self.excite_rate * w
        return p

    def _excite(self) -> None:
        """Spontaneously excite excitable cells in place ("electron injection"): arrows
        keep their direction, confluents get the pending bit. Unlike ``_mutate`` this
        never rewrites structure -- it only fires what is already there."""
        if not (self.excite_on and self.excite_rate > 0):
            return
        bb = self.world.active_bbox()
        if bb.empty:
            return
        sub = self.world.grid[bb.y0 : bb.y1 + 1, bb.x0 : bb.x1 + 1]  # view
        mask = self._exc_rng.random(sub.shape) < self._excite_p[sub]
        if mask.any():
            sub[mask] = self._excite_map[sub[mask]]

    def _advance(self, n: int) -> None:
        """Advance n ticks: inject on period, mutate, excite, then step; record events
        only on the final tick (that's what the overlay displays)."""
        for i in range(n):
            if self.inject_on and self.world.tick % self.inject_period == 0:
                self._inject()
            self._mutate()
            self._excite()
            self.world.step(record_events=(i == n - 1))
        if self.recorder is not None:
            self.recorder.maybe_snapshot(self.world)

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
        if self.inject_on:
            if self.inject_state == RANDOM_INJECT:
                what = f"rand[{min(self.inject_pool)}-{max(self.inject_pool)}]"
            else:
                what = f"{self.inject_state}:{NAMES.get(self.inject_state, '?')}"
            lines.append(f"inject {self.inject_edge} {what} /{self.inject_period}")
        if self.mutation_on and self.mutation_rate > 0:
            lines.append(f"mutate {self.mutation_rate:.1e}/cell/tick")
        if self.excite_on and self.excite_rate > 0:
            lines.append(f"excite {self.excite_rate:.1e}/cell/tick")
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
        if self.metrics_window is not None:
            self.metrics_window.render(
                self.tracker, PALETTES[self.palette_name], self.screen
            )
        self.pygame.display.flip()

    # --- events ---
    def _reset(self) -> None:
        self.world = World.from_pattern(
            self._initial, lut=self.world.lut, bounded=self.bounded
        )
        if self.inject_on:
            self._recompute_inject_cells()
        if self.recorder is not None:
            self.recorder.note_reset(self.world)

    def _cycle_inject_state(self) -> None:
        """Cycle the injected state: random pool first, then inward special/ordinary,
        then the individual excited directions for experimentation."""
        candidates = [
            RANDOM_INJECT,
            inward_state(self.inject_edge, "special"),
            inward_state(self.inject_edge, "ordinary"),
        ] + [s for s in (13, 14, 15, 16, 21, 22, 23, 24)]
        # de-dup while preserving order
        seen, ordered = set(), []
        for s in candidates:
            if s not in seen:
                seen.add(s)
                ordered.append(s)
        try:
            idx = ordered.index(self.inject_state)
        except ValueError:
            idx = -1
        self.inject_state = ordered[(idx + 1) % len(ordered)]

    def _reroll(self) -> None:
        """Generate a fresh random soup (random mode only)."""
        if not self.random_spec:
            return
        spec = self.random_spec
        spec["seed"] = None if spec.get("seed") is None else spec["seed"] + 1
        grid = random_grid(spec["shape"], spec.get("weights"), spec.get("seed"))
        self._initial = grid.copy()
        self.world = World.from_pattern(grid, lut=self.world.lut, bounded=self.bounded)
        bb = self.world.active_bbox()
        ox, oy = self.world.origin
        self.camera.fit(bb.x0 + ox, bb.y0 + oy, bb.x1 + ox, bb.y1 + oy)
        if self.inject_on:
            self._recompute_inject_cells()
        if self.recorder is not None:
            self.recorder.note_reset(self.world)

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
                self._advance(1)
            elif ev.key == pg.K_LEFTBRACKET:
                self.tpf_idx = max(0, self.tpf_idx - 1)
            elif ev.key == pg.K_RIGHTBRACKET:
                self.tpf_idx = min(len(_TPF_STEPS) - 1, self.tpf_idx + 1)
            elif ev.key == pg.K_j:
                self._advance(1000)
            elif ev.key == pg.K_r:
                self._reset()
            elif ev.key == pg.K_n:
                self._reroll()
            elif ev.key == pg.K_i:
                self.inject_on = not self.inject_on
                if self.inject_on:
                    self._recompute_inject_cells()
            elif ev.key == pg.K_k:
                self._cycle_inject_state()
            elif ev.key == pg.K_9:
                self.inject_period = max(1, self.inject_period - 1)
            elif ev.key == pg.K_0:
                self.inject_period += 1
            elif ev.key == pg.K_m:
                if self.mutation_rate <= 0:
                    self.mutation_rate = 0.001  # sensible default when toggled on live
                self.mutation_on = not self.mutation_on
            elif ev.key == pg.K_x:
                if self.excite_rate <= 0:
                    self.excite_rate = 0.001  # sensible default when toggled on live
                    self._excite_p = self._build_excite_p()
                self.excite_on = not self.excite_on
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
                self._advance(self.ticks_per_frame)
            self._sample_metrics()
            self.render()
            self.clock.tick(60)
        if self.recorder is not None:
            self.recorder.finalize(self.world, self.tracker)
        if self.metrics_window is not None:
            self.metrics_window.close()
        self.pygame.quit()


def launch(
    pattern_path: str | None = None,
    headless_frames: int = 0,
    save_png: str | None = None,
    random_spec: dict | None = None,
    inject_edge: str | None = None,
    inject_state: int | None = None,
    inject_period: int = 3,
    inject_pool: list[int] | None = None,
    inject_weights: list[float] | None = None,
    mutation_rate: float = 0.0,
    mutation_pool: list[int] | None = None,
    mutation_weights: list[float] | None = None,
    excite_rate: float = 0.0,
    excite_pool: list[int] | None = None,
    excite_weights: list[float] | None = None,
    bounded: bool = False,
    metrics_enabled: bool = False,
    metrics_every: int = 50,
    record_spec: dict | None = None,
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

    from .. import fast

    lut = load_lut()
    fast.warmup(lut)  # compile the numba kernels up front (no first-step stall)
    if random_spec is not None:
        grid = random_grid(
            random_spec["shape"], random_spec.get("weights"), random_spec.get("seed")
        )
    else:
        grid = rle.read_file(pattern_path).grid
    world = World.from_pattern(grid, lut=lut, bounded=bounded)
    recorder = None
    if record_spec is not None:
        from ..recorder import Recorder

        recorder = Recorder(record_spec)
    viewer = Viewer(
        world, grid, random_spec=random_spec,
        inject_edge=inject_edge, inject_state=inject_state, inject_period=inject_period,
        inject_pool=inject_pool, inject_weights=inject_weights,
        mutation_rate=mutation_rate, mutation_pool=mutation_pool,
        mutation_weights=mutation_weights, excite_rate=excite_rate,
        excite_pool=excite_pool, excite_weights=excite_weights, bounded=bounded,
        metrics_enabled=metrics_enabled, metrics_every=metrics_every,
        recorder=recorder,
    )

    if headless_frames > 0:
        import pygame

        viewer.playing = True
        for _ in range(headless_frames):
            if viewer.ticks_per_frame > 1:
                viewer.world.run(viewer.ticks_per_frame - 1)
            viewer.world.step()
            viewer._sample_metrics()
            if viewer.recorder is not None:
                viewer.recorder.maybe_snapshot(viewer.world)
            viewer.render()
        if save_png:
            pygame.image.save(viewer.screen, save_png)
        arr = pygame.surfarray.array3d(viewer.screen).transpose(1, 0, 2)
        if viewer.recorder is not None:
            viewer.recorder.finalize(viewer.world, viewer.tracker)
        pygame.quit()
        return arr

    viewer.run()
    return None
