#!/usr/bin/env python3
"""Build a deck-style PDF from docs/approach_deck.md using ReportLab."""

from __future__ import annotations

from pathlib import Path
from textwrap import wrap

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "approach_deck.md"
OUTPUT = ROOT / "approach_deck.pdf"
PAGE_SIZE = landscape((13.333 * inch, 7.5 * inch))


def parse_slides(markdown: str) -> list[tuple[str, list[str]]]:
    slides: list[tuple[str, list[str]]] = []
    title = ""
    bullets: list[str] = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# "):
            if title:
                slides.append((title, bullets))
            title = line[2:].strip()
            bullets = []
        elif line.startswith("## "):
            if title:
                slides.append((title, bullets))
            title = line[3:].strip()
            bullets = []
        elif line.startswith("- "):
            bullets.append(line[2:].strip())
    if title:
        slides.append((title, bullets))
    return slides


def draw_wrapped(c: canvas.Canvas, text: str, x: float, y: float, width_chars: int, leading: float) -> float:
    for line in wrap(text, width=width_chars):
        c.drawString(x, y, line)
        y -= leading
    return y


def build_pdf() -> None:
    slides = parse_slides(SOURCE.read_text(encoding="utf-8"))
    c = canvas.Canvas(str(OUTPUT), pagesize=PAGE_SIZE)
    width, height = PAGE_SIZE

    for index, (title, bullets) in enumerate(slides, start=1):
        c.setFillColor(colors.HexColor("#0f172a"))
        c.rect(0, 0, width, height, fill=True, stroke=False)
        c.setFillColor(colors.HexColor("#38bdf8"))
        c.rect(0, height - 0.18 * inch, width, 0.18 * inch, fill=True, stroke=False)

        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 34)
        c.drawString(0.75 * inch, height - 1.25 * inch, title)

        c.setFont("Helvetica", 18)
        y = height - 2.15 * inch
        for bullet in bullets:
            c.setFillColor(colors.HexColor("#38bdf8"))
            c.circle(0.9 * inch, y + 0.08 * inch, 0.055 * inch, fill=True, stroke=False)
            c.setFillColor(colors.HexColor("#e5e7eb"))
            y = draw_wrapped(c, bullet, 1.1 * inch, y, 88, 0.30 * inch)
            y -= 0.14 * inch

        c.setFillColor(colors.HexColor("#94a3b8"))
        c.setFont("Helvetica", 10)
        c.drawRightString(width - 0.7 * inch, 0.45 * inch, f"Redrob ranking approach | {index}/{len(slides)}")
        c.showPage()

    c.save()
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    build_pdf()
