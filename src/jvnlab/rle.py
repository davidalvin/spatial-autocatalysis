"""Reader/writer for Golly extended (multistate) RLE.

JvN29 patterns use Golly's multistate RLE, not the two-state ``b``/``o`` form:

    state 0        -> ``.``   (also accepted: ``b``)
    states 1..24   -> ``A``..``X``
    states 25..255 -> a two-character token: prefix ``p``..``y`` then ``A``..``X``,
                      where prefix ``p`` adds 24, ``q`` adds 48, ...:
                          state = (prefix - 'p' + 1) * 24 + (letter - 'A' + 1)
                      e.g. ``pA`` = 25, ``pD`` = 28.

Row terminator ``$`` (optionally run-length prefixed), pattern terminator ``!``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_HEADER_RE = re.compile(
    r"x\s*=\s*(\d+)\s*,\s*y\s*=\s*(\d+)\s*(?:,\s*rule\s*=\s*(\S+))?",
    re.IGNORECASE,
)


@dataclass
class Pattern:
    """A decoded RLE pattern. ``grid`` is ``uint8`` with shape (height, width),
    row 0 = top. ``rule`` is the rule string from the header (e.g. ``JvN29``)."""

    grid: np.ndarray
    rule: str | None

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    @property
    def population(self) -> int:
        return int(np.count_nonzero(self.grid))


def _token_to_state(prefix: str, letter: str) -> int:
    if letter == "." or letter == "b":
        return 0
    if letter == "o":  # two-state 'alive'
        return 1
    base = ord(letter) - ord("A") + 1
    if prefix:
        base += (ord(prefix) - ord("p") + 1) * 24
    return base


def parse(text: str) -> Pattern:
    """Parse extended RLE text into a :class:`Pattern`."""
    width = height = None
    rule = None
    body_lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        if width is None and (m := _HEADER_RE.match(line.strip())):
            width, height, rule = int(m.group(1)), int(m.group(2)), m.group(3)
            continue
        body_lines.append(line)

    if width is None or height is None:
        raise ValueError("RLE header (x = .., y = ..) not found")

    grid = np.zeros((height, width), dtype=np.uint8)
    body = "".join(body_lines)

    x = y = 0
    run = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch.isdigit():
            run = run * 10 + (ord(ch) - ord("0"))
            i += 1
            continue
        if ch == "!":
            break
        if ch.isspace():
            i += 1
            continue
        count = run if run > 0 else 1
        run = 0
        if ch == "$":
            y += count
            x = 0
            i += 1
            continue
        # cell token (possibly two chars)
        prefix = ""
        if "p" <= ch <= "y":
            prefix = ch
            i += 1
            if i >= n:
                raise ValueError("RLE ended after multistate prefix")
            ch = body[i]
        state = _token_to_state(prefix, ch)
        if y < height:
            xe = min(x + count, width)
            if state != 0 and x < width:
                grid[y, x:xe] = state
        x += count
        i += 1

    return Pattern(grid=grid, rule=rule)


def read_file(path: str) -> Pattern:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse(f.read())


def _state_to_token(state: int) -> str:
    if state == 0:
        return "."
    if state <= 24:
        return chr(ord("A") + state - 1)
    prefix = (state - 1) // 24  # 1 -> 'p'
    letter = (state - 1) % 24
    return chr(ord("p") + prefix - 1) + chr(ord("A") + letter)


def to_rle(grid: np.ndarray, rule: str = "JvN29") -> str:
    """Encode a 2D uint8 grid as extended RLE text (trimmed to its bounding box)."""
    ys, xs = np.nonzero(grid)
    if len(xs) == 0:
        return f"x = 0, y = 0, rule = {rule}\n!\n"
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    sub = grid[y0 : y1 + 1, x0 : x1 + 1]
    h, w = sub.shape

    out: list[str] = [f"x = {w}, y = {h}, rule = {rule}"]
    line = ""

    def emit(tok: str) -> None:
        nonlocal line
        if len(line) + len(tok) > 70:
            out.append(line)
            line = ""
        line += tok

    pending_rows = 0  # blank $ runs deferred until real content follows
    for r in range(h):
        # run-length encode this row
        row = sub[r]
        segments: list[tuple[int, int]] = []
        c = 0
        while c < w:
            v = int(row[c])
            j = c
            while j < w and int(row[j]) == v:
                j += 1
            segments.append((v, j - c))
            c = j
        # drop trailing zeros in the row (they don't need encoding)
        while segments and segments[-1][0] == 0:
            segments.pop()
        if r > 0:
            pending_rows += 1
        if segments:
            if pending_rows:
                emit(("" if pending_rows == 1 else str(pending_rows)) + "$")
                pending_rows = 0
            for v, cnt in segments:
                tok = _state_to_token(v)
                emit(tok if cnt == 1 else f"{cnt}{tok}")
    if line:
        out.append(line)
    out[-1] = out[-1] + "!"
    return "\n".join(out) + "\n"
