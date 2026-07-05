#!/usr/bin/env python3
"""Render paper/paper.html to paper/paper.pdf via headless Chromium (Playwright).
Animated GIFs render as their first frame in the PDF (captions note this)."""
import os

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "paper.html")
OUT = os.path.join(HERE, "paper.pdf")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto("file://" + SRC, wait_until="networkidle")
    page.emulate_media(media="print")
    page.pdf(
        path=OUT,
        format="Letter",
        print_background=True,
        prefer_css_page_size=False,
        margin={"top": "0.7in", "bottom": "0.7in", "left": "0.7in", "right": "0.7in"},
    )
    browser.close()
print("wrote", OUT, os.path.getsize(OUT), "bytes")
