#!/usr/bin/env python3
"""Produce a single self-contained HTML file: paper.html with every figure
(PNG + animated GIF) inlined as a base64 data URI. One portable file that opens
in any browser with the animations intact."""
import base64
import mimetypes
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "paper.html")
OUT = os.path.join(HERE, "paper_standalone.html")

html = open(SRC, encoding="utf-8").read()


def datauri(path):
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    b64 = base64.b64encode(open(path, "rb").read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def repl(m):
    src = m.group(1)
    path = os.path.join(HERE, src)
    if not os.path.exists(path):
        print("  ! missing:", src)
        return m.group(0)
    return f'src="{datauri(path)}"'


html2, n = re.subn(r'src="(figures/[^"]+)"', repl, html)
open(OUT, "w", encoding="utf-8").write(html2)
print(f"inlined {n} figures -> {OUT} ({os.path.getsize(OUT)/1e6:.2f} MB)")
