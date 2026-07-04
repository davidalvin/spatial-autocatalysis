"""Legend layout: which states to show, grouped, with human labels.

Each row is (label, [states]); the viewer draws a color swatch + glyph 'chip' for every
state in the row so the color/glyph mapping is self-documenting. Transmission rows list
the four directions (E, N, W, S) in order.
"""

from __future__ import annotations

LEGEND_ROWS: list[tuple[str, list[int]]] = [
    ("ground", [0]),
    ("construction 1-8", [1, 2, 3, 4, 5, 6, 7, 8]),
    ("ordinary  (E N W S)", [9, 10, 11, 12]),
    ("ordinary  excited", [13, 14, 15, 16]),
    ("special   (E N W S)", [17, 18, 19, 20]),
    ("special   excited", [21, 22, 23, 24]),
    ("confluent", [25, 26, 27, 28]),
]

EVENT_LEGEND: list[tuple[str, int]] = [
    ("construction", 1),
    ("destruction", 2),
    ("excitation", 3),
    ("decay", 4),
    ("construct-step", 5),
    ("confluent-change", 6),
    ("other", 7),
]
