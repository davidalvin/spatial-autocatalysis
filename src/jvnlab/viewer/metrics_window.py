"""A second OS window that shows the metrics line charts.

Renders the charts to an offscreen pygame Surface, then uploads it to a second SDL window
(``pygame._sdl2.video``) as a texture. If a second window can't be created, it degrades to
an overlay drawn into the main window (toggle with the viewer's metrics key)."""

from __future__ import annotations

from . import charts

DEFAULT_SIZE = (780, 600)


class MetricsWindow:
    def __init__(self, pygame, size=DEFAULT_SIZE):
        self.pygame = pygame
        self.size = size
        self.surface = pygame.Surface(size)
        self.font = pygame.font.SysFont("monospace", 14, bold=True)
        self.small = pygame.font.SysFont("monospace", 11)
        self.mode = "overlay"  # falls back to overlay if the window can't be made
        self._tex = None
        try:
            from pygame._sdl2.video import Renderer, Texture, Window

            self._Texture = Texture
            self.window = Window("JvN metrics", size=size)
            self.renderer = Renderer(self.window)
            self.mode = "window"
        except Exception as e:  # pragma: no cover - depends on platform
            print(f"[jvnlab] second metrics window unavailable ({e}); using overlay")

    def _draw_surface(self, tracker, palette) -> None:
        charts.render_charts(
            self.pygame, self.surface, tracker, palette, self.font, self.small
        )

    def render(self, tracker, palette, main_screen=None) -> None:
        """Render charts. In 'window' mode to the second window; otherwise blit onto
        ``main_screen`` as an overlay in the bottom-right."""
        self._draw_surface(tracker, palette)
        if self.mode == "window":
            try:
                tex = self._Texture.from_surface(self.renderer, self.surface)
                self.renderer.clear()
                tex.draw()
                self.renderer.present()
                return
            except Exception as e:  # pragma: no cover
                print(f"[jvnlab] metrics window error ({e}); switching to overlay")
                self.mode = "overlay"
        if main_screen is not None:
            sw, sh = main_screen.get_size()
            w, h = self.size
            scale = min(1.0, (sw * 0.5) / w, (sh * 0.8) / h)
            small = self.pygame.transform.scale(self.surface, (int(w * scale), int(h * scale)))
            main_screen.blit(small, (sw - small.get_width() - 8, sh - small.get_height() - 8))

    def close(self) -> None:
        if self.mode == "window":
            try:
                self.window.destroy()
            except Exception:
                pass
            self.mode = "overlay"
