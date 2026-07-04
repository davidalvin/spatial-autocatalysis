"""2D camera: maps between world cells and screen pixels with pan/zoom."""

from __future__ import annotations


class Camera:
    def __init__(self, screen_w: int, screen_h: int, zoom: float = 1.0):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.zoom = zoom            # pixels per world cell
        self.cx = 0.0               # world cell at screen centre (x)
        self.cy = 0.0               # world cell at screen centre (y)

    def world_to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        sx = (wx - self.cx) * self.zoom + self.screen_w / 2
        sy = (wy - self.cy) * self.zoom + self.screen_h / 2
        return sx, sy

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        wx = (sx - self.screen_w / 2) / self.zoom + self.cx
        wy = (sy - self.screen_h / 2) / self.zoom + self.cy
        return wx, wy

    def visible_world_rect(self) -> tuple[float, float, float, float]:
        """Return (x0, y0, x1, y1) world bounds visible on screen (floats)."""
        x0, y0 = self.screen_to_world(0, 0)
        x1, y1 = self.screen_to_world(self.screen_w, self.screen_h)
        return x0, y0, x1, y1

    def pan_pixels(self, dx: float, dy: float) -> None:
        self.cx -= dx / self.zoom
        self.cy -= dy / self.zoom

    def zoom_at(self, sx: float, sy: float, factor: float) -> None:
        """Zoom by ``factor`` keeping the world point under (sx, sy) fixed."""
        wx, wy = self.screen_to_world(sx, sy)
        self.zoom = max(0.02, min(64.0, self.zoom * factor))
        # re-anchor so (wx, wy) stays under the cursor
        self.cx = wx - (sx - self.screen_w / 2) / self.zoom
        self.cy = wy - (sy - self.screen_h / 2) / self.zoom

    def center_on(self, wx: float, wy: float) -> None:
        self.cx = wx
        self.cy = wy

    def fit(self, x0: int, y0: int, x1: int, y1: int, pad: float = 1.1) -> None:
        """Fit the world box [x0,x1]x[y0,y1] into the viewport."""
        w = max(1, x1 - x0 + 1)
        h = max(1, y1 - y0 + 1)
        self.zoom = max(0.02, min(64.0, min(self.screen_w / (w * pad), self.screen_h / (h * pad))))
        self.cx = (x0 + x1) / 2
        self.cy = (y0 + y1) / 2
