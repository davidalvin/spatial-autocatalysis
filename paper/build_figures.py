#!/usr/bin/env python3
"""Build all figure assets for the JvN29 noise-driven-structure paper.

Reads the recorded run folders (frames/*.png, run.gif, closeup.gif) and the
campaign summary.csv, and writes montages + a filmstrip + parallel animated
GIFs into paper/figures/.
"""
import csv
import glob
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# ---- run metadata (order = campaign order) --------------------------------
RUNS = [
    ("e01-baseline",  "baseline",        "no noise"),
    ("e02-mut-1e-6",  "mutation",        "1e-6"),
    ("e03-mut-1e-5",  "mutation",        "1e-5"),
    ("e04-mut-1e-4",  "mutation",        "1e-4"),
    ("e05-mut-1e-3",  "mutation",        "1e-3"),
    ("e06-exc-1e-5",  "excitation",      "1e-5"),
    ("e07-exc-1e-4",  "excitation",      "1e-4"),
    ("e08-exc-1e-3",  "excitation",      "1e-3"),
    ("e09-mix-lo",    "mix",             "mut 1e-6 + exc 1e-4"),
    ("e10-mix-hi",    "mix",             "mut 1e-5 + exc 1e-4"),
]

# map name -> run_dir from summary.csv
DIRS, POP, RATIO = {}, {}, {}
with open(os.path.join(ROOT, "experiments", "summary.csv")) as f:
    for r in csv.DictReader(f):
        DIRS[r["name"]] = os.path.join(ROOT, r["run_dir"])
        POP[r["name"]] = int(r["final_population"])
        RATIO[r["name"]] = float(r["ratio_end"])


def _tk(k):
    """Format a tick count given in thousands: 200 -> '200k', 2000 -> '2M'."""
    if k >= 1000:
        m = k / 1000
        return (f"{m:.1f}M".replace(".0M", "M"))
    return f"{k}k"


def font(sz):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def font_r(sz):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()


BG = (14, 16, 22)
FG = (232, 234, 240)
MUTE = (150, 156, 170)
ACCENT = (120, 200, 255)


def final_frame(name):
    fs = sorted(glob.glob(os.path.join(DIRS[name], "frames", "*.png")))
    return Image.open(fs[-1]).convert("RGB")


def frame_at(name, idx):
    fs = sorted(glob.glob(os.path.join(DIRS[name], "frames", "*.png")))
    return Image.open(fs[idx]).convert("RGB")


def label_panel(img, title, sub, extra=None, pad=8, th=44):
    """Return a copy of img with a caption bar underneath."""
    w, h = img.size
    panel = Image.new("RGB", (w, h + th), BG)
    panel.paste(img, (0, 0))
    d = ImageDraw.Draw(panel)
    d.text((pad, h + 5), title, font=font(19), fill=FG)
    tw = d.textlength(title, font=font(19))
    d.text((pad + tw + 8, h + 7), sub, font=font_r(16), fill=ACCENT)
    if extra:
        d.text((pad, h + 25), extra, font=font_r(13), fill=MUTE)
    return panel


# ---------------------------------------------------------------------------
# FIG 1 — hero / money shot: richest run final state, big, with a closeup inset
# ---------------------------------------------------------------------------
def build_hero():
    name = "e10-mix-hi"
    base = final_frame(name).resize((900, 900), Image.NEAREST)
    # closeup inset: crop a lively 90x90 region from the source frame and blow up
    src = final_frame(name)
    cw = 84
    cx, cy = 70, 250
    crop = src.crop((cx, cy, cx + cw, cy + cw)).resize((300, 300), Image.NEAREST)
    d = ImageDraw.Draw(base)
    # source rect on the big image (scale factor 900/606)
    s = 900 / 606
    d.rectangle([cx * s, cy * s, (cx + cw) * s, (cy + cw) * s],
                outline=ACCENT, width=3)
    # paste inset bottom-right with border
    ins = Image.new("RGB", (308, 308), ACCENT)
    ins.paste(crop, (4, 4))
    base.paste(ins, (900 - 308 - 12, 900 - 308 - 12))
    base.save(os.path.join(FIG, "fig_hero.png"))
    print("wrote fig_hero.png", base.size)


# ---------------------------------------------------------------------------
# FIG 2 — evolution filmstrip of the richest run (t = 0 .. 2M)
# ---------------------------------------------------------------------------
def build_evolution():
    name = "e10-mix-hi"
    idxs = [0, 2, 5, 10, 15, 20]  # t = 0,200k,500k,1M,1.5M,2M (snapshot step=100k)
    cell = 300
    tiles = []
    for i in idxs:
        im = frame_at(name, i).resize((cell, cell), Image.NEAREST)
        tiles.append(label_panel(im, f"t = {_tk(i*100)}", "", th=30))
    w = tiles[0].size[0]
    h = tiles[0].size[1]
    strip = Image.new("RGB", (w * len(tiles) + 6 * (len(tiles) - 1), h), BG)
    x = 0
    for t in tiles:
        strip.paste(t, (x, 0))
        x += w + 6
    strip.save(os.path.join(FIG, "fig_evolution.png"))
    print("wrote fig_evolution.png", strip.size)


# ---------------------------------------------------------------------------
# FIG 3 — final-structures contact sheet: all 10 runs, 2 rows x 5 cols
# ---------------------------------------------------------------------------
def build_final_grid():
    cell = 300
    cols, rows = 5, 2
    tiles = []
    for name, fam, param in RUNS:
        im = final_frame(name).resize((cell, cell), Image.NEAREST)
        extra = f"pop {POP[name]:,}   ratio {RATIO[name]:.2f}"
        tiles.append(label_panel(im, fam, param, extra))
    w, h = tiles[0].size
    gap = 6
    grid = Image.new("RGB",
                     (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), BG)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid.paste(t, (gap + c * (w + gap), gap + r * (h + gap)))
    grid.save(os.path.join(FIG, "fig_final_grid.png"))
    print("wrote fig_final_grid.png", grid.size)


# ---------------------------------------------------------------------------
# FIG 4 — parallel animated GIF: all 10 run.gifs tiled, playing in lockstep
# ---------------------------------------------------------------------------
def _read_gif_frames(path, size):
    im = Image.open(path)
    out = []
    try:
        n = im.n_frames
    except Exception:
        n = 1
    for i in range(n):
        im.seek(i)
        out.append(im.convert("RGB").resize((size, size), Image.NEAREST))
    return out


def build_parallel_gif():
    cell = 250
    cols, rows = 5, 2
    lab_h = 26
    per = []
    n_frames = 21
    for name, fam, param in RUNS:
        frs = _read_gif_frames(os.path.join(DIRS[name], "run.gif"), cell)
        # pad/truncate to n_frames
        if len(frs) < n_frames:
            frs += [frs[-1]] * (n_frames - len(frs))
        per.append(frs[:n_frames])
    gap = 5
    tw = cols * cell + (cols + 1) * gap
    th = rows * (cell + lab_h) + (rows + 1) * gap
    out_frames = []
    for k in range(n_frames):
        canvas = Image.new("RGB", (tw, th), BG)
        d = ImageDraw.Draw(canvas)
        for i, (name, fam, param) in enumerate(RUNS):
            r, c = divmod(i, cols)
            x = gap + c * (cell + gap)
            y = gap + r * (cell + lab_h)
            canvas.paste(per[i][k], (x, y))
            d.text((x + 3, y + cell + 3), f"{fam} {param}", font=font_r(13), fill=FG)
        d.text((tw - 150, th - 20), f"t = {_tk(k*100)}", font=font(16), fill=ACCENT)
        out_frames.append(canvas)
    out_frames[0].save(
        os.path.join(FIG, "fig_parallel.gif"), save_all=True,
        append_images=out_frames[1:], duration=350, loop=0, optimize=True)
    print("wrote fig_parallel.gif", out_frames[0].size, n_frames, "frames")


# ---------------------------------------------------------------------------
# FIG 5 — parallel CLOSEUP GIF: native-res closeups of all 10, in lockstep
# ---------------------------------------------------------------------------
def build_closeup_gif():
    cell = 200  # closeups are 202px native
    cols, rows = 5, 2
    lab_h = 24
    n_frames = 120  # last 120 of the 200 closeup frames
    per = []
    for name, fam, param in RUNS:
        frs = _read_gif_frames(os.path.join(DIRS[name], "closeup.gif"), cell)
        frs = frs[-n_frames:] if len(frs) >= n_frames else frs + [frs[-1]] * (n_frames - len(frs))
        per.append(frs)
    gap = 5
    tw = cols * cell + (cols + 1) * gap
    th = rows * (cell + lab_h) + (rows + 1) * gap
    out_frames = []
    step = 2  # subsample for size
    for k in range(0, n_frames, step):
        canvas = Image.new("RGB", (tw, th), BG)
        d = ImageDraw.Draw(canvas)
        for i, (name, fam, param) in enumerate(RUNS):
            r, c = divmod(i, cols)
            x = gap + c * (cell + gap)
            y = gap + r * (cell + lab_h)
            canvas.paste(per[i][k], (x, y))
            d.text((x + 3, y + cell + 2), f"{fam} {param}", font=font_r(12), fill=FG)
        out_frames.append(canvas)
    out_frames[0].save(
        os.path.join(FIG, "fig_closeups.gif"), save_all=True,
        append_images=out_frames[1:], duration=80, loop=0, optimize=True)
    print("wrote fig_closeups.gif", out_frames[0].size, len(out_frames), "frames")


if __name__ == "__main__":
    build_hero()
    build_evolution()
    build_final_grid()
    build_parallel_gif()
    build_closeup_gif()
