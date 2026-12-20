"""Generate synthetic screenshots used to develop and regression-test the pipeline.

The images imitate the kinds of screens the translator targets: application UI
(light and dark), game dialogue boxes over busy scenery, and manga pages with
vertical Japanese text. They are drawn with Qt so they need no network or
real screenshots.

Usage:  python tools/make_samples.py [output_dir]
"""
from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    # Headless Linux only: the offscreen platform cannot see system fonts on Windows.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QGuiApplication, QImage,
                           QLinearGradient, QPainter, QPainterPath, QPen,
                           QRadialGradient)

UI_FONT = "Segoe UI"
JP_FONT = "Yu Gothic UI"
GAME_FONT = "Trebuchet MS"


def font(family: str, px: int, weight=QFont.Weight.Normal) -> QFont:
    f = QFont(family)
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


def new_image(w: int, h: int, color: str) -> tuple[QImage, QPainter]:
    img = QImage(w, h, QImage.Format.Format_RGB32)
    img.fill(QColor(color))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    return img, p


def wrap(p: QPainter, text: str, width: float) -> list[str]:
    words, lines, cur = text.split(), [], ""
    fm = p.fontMetrics()
    for w in words:
        trial = f"{cur} {w}".strip()
        if fm.horizontalAdvance(trial) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def paragraph(p: QPainter, x: float, y: float, width: float, text: str, line_h: float) -> float:
    for i, line in enumerate(wrap(p, text, width)):
        p.drawText(QPointF(x, y + i * line_h), line)
    return y + len(wrap(p, text, width)) * line_h


def outlined_text(p: QPainter, x: float, y: float, text: str, f: QFont,
                  fill: str, outline: str, width: float) -> None:
    path = QPainterPath()
    path.addText(QPointF(x, y), f, text)
    p.setPen(QPen(QColor(outline), width, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(fill))
    p.drawPath(path)


def ui_window(dark: bool) -> QImage:
    bg, side, fg, sub, accent = (
        ("#1f1f1f", "#2b2b2b", "#f0f0f0", "#a8a8a8", "#3b82f6") if dark
        else ("#f6f6f6", "#ebebeb", "#1b1b1b", "#5f5f5f", "#2563eb"))
    img, p = new_image(1280, 720, bg)
    p.fillRect(0, 0, 1280, 40, QColor(side))
    p.setPen(QColor(fg))
    p.setFont(font(UI_FONT, 14))
    p.drawText(QPointF(16, 26), "Settings")
    p.fillRect(0, 40, 260, 680, QColor(side))
    items = ["General", "Appearance", "Privacy & Security", "Notifications", "Keyboard Shortcuts", "About"]
    for i, it in enumerate(items):
        y = 90 + i * 40
        if it == "Appearance":
            p.fillRect(QRectF(8, y - 24, 244, 34), QColor(accent).lighter(170) if not dark else QColor("#37373d"))
        p.setPen(QColor(fg))
        p.setFont(font(UI_FONT, 15))
        p.drawText(QPointF(24, y), it)
    p.setFont(font(UI_FONT, 28, QFont.Weight.DemiBold))
    p.drawText(QPointF(300, 100), "Appearance")
    p.setFont(font(UI_FONT, 16))
    p.setPen(QColor(sub))
    paragraph(p, 300, 140, 640,
              "Choose how the application looks on your device. Changes are applied "
              "immediately and will be saved automatically for your next session.", 24)
    # gradient banner
    grad = QLinearGradient(300, 220, 1180, 300)
    grad.setColorAt(0, QColor("#7c3aed"))
    grad.setColorAt(1, QColor("#06b6d4"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(grad))
    p.drawRoundedRect(QRectF(300, 210, 880, 90), 12, 12)
    p.setPen(QColor("white"))
    p.setFont(font(UI_FONT, 22, QFont.Weight.Bold))
    p.drawText(QPointF(330, 250), "New themes are available")
    p.setFont(font(UI_FONT, 15))
    p.drawText(QPointF(330, 280), "Try the redesigned high contrast mode today.")
    # options
    p.setPen(QColor(fg))
    p.setFont(font(UI_FONT, 15))
    for i, label in enumerate(["Show line numbers", "Use system accent color", "Reduce motion"]):
        y = 350 + i * 40
        p.setPen(QPen(QColor(sub), 1.5))
        p.setBrush(QColor(accent) if i != 1 else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(300, y - 15, 18, 18), 4, 4)
        p.setPen(QColor(fg))
        p.drawText(QPointF(330, y), label)
    # buttons
    p.setPen(QPen(QColor(sub), 1))
    p.setBrush(QColor(side))
    p.drawRoundedRect(QRectF(940, 640, 110, 38), 6, 6)
    p.setPen(QColor(fg))
    p.drawText(QRectF(940, 640, 110, 38), Qt.AlignmentFlag.AlignCenter, "Cancel")
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(accent))
    p.drawRoundedRect(QRectF(1066, 640, 110, 38), 6, 6)
    p.setPen(QColor("white"))
    p.drawText(QRectF(1066, 640, 110, 38), Qt.AlignmentFlag.AlignCenter, "Apply")
    p.setPen(QColor(sub))
    p.setFont(font(UI_FONT, 12))
    p.drawText(QPointF(300, 690), "Version 2.4.1 (build 1187)")
    p.end()
    return img


def scenery(w: int, h: int, seed: int) -> tuple[QImage, QPainter]:
    rnd = random.Random(seed)
    img, p = new_image(w, h, "#000")
    sky = QLinearGradient(0, 0, 0, h)
    sky.setColorAt(0, QColor("#2c4f8a"))
    sky.setColorAt(0.55, QColor("#e9a66b"))
    sky.setColorAt(1, QColor("#3b5d2e"))
    p.fillRect(0, 0, w, h, QBrush(sky))
    for _ in range(40):
        g = QRadialGradient(rnd.uniform(0, w), rnd.uniform(0, h), rnd.uniform(30, 160))
        c = QColor.fromHsv(rnd.randint(0, 359), rnd.randint(60, 200), rnd.randint(80, 240), 110)
        g.setColorAt(0, c)
        c2 = QColor(c)
        c2.setAlpha(0)
        g.setColorAt(1, c2)
        p.fillRect(0, 0, w, h, QBrush(g))
    p.setPen(QPen(QColor(30, 40, 20, 160), 3))
    for _ in range(60):
        x, y = rnd.uniform(0, w), rnd.uniform(h * 0.5, h)
        p.drawLine(QPointF(x, y), QPointF(x + rnd.uniform(-20, 20), y - rnd.uniform(20, 90)))
    return img, p


def game_dialog(lang: str) -> QImage:
    img, p = scenery(1280, 720, 7 if lang == "en" else 11)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(10, 14, 30, 190))
    p.drawRoundedRect(QRectF(90, 500, 1100, 190), 16, 16)
    p.setBrush(QColor(120, 40, 60, 230))
    p.drawRoundedRect(QRectF(110, 470, 170, 44), 10, 10)
    if lang == "en":
        name, lines = "Aria", ["We have to hurry! The bridge won't hold much",
                               "longer, and the guards are right behind us."]
        f = font(GAME_FONT, 30, QFont.Weight.Bold)
        hud = ["HP 120/150", "Quest: Find the lost key"]
    else:
        name, lines = "アリア", ["このままじゃ間に合わない！",
                                "橋が落ちる前に、急いで渡ろう。"]
        f = font(JP_FONT, 32, QFont.Weight.Bold)
        hud = ["HP 120/150", "クエスト：失われた鍵を探せ"]
    outlined_text(p, 130, 502, name, font(f.family(), 26, QFont.Weight.Bold), "#ffe08a", "#2a0a10", 4)
    for i, line in enumerate(lines):
        outlined_text(p, 130, 570 + i * 48, line, f, "#ffffff", "#101018", 5)
    hf = font(f.family(), 22, QFont.Weight.Bold)
    for i, t in enumerate(hud):
        # drop shadow HUD text
        p.setFont(hf)
        p.setPen(QColor(0, 0, 0, 200))
        p.drawText(QPointF(32 + 2, 48 + i * 36 + 2), t)
        p.setPen(QColor("#f5f5f5"))
        p.drawText(QPointF(32, 48 + i * 36), t)
    p.end()
    return img


def vertical_text(p: QPainter, x_right: float, y_top: float, columns: list[str], f: QFont, pitch: float) -> None:
    p.setFont(f)
    fm = p.fontMetrics()
    size = f.pixelSize()
    rotate = set("ー〜…")
    for ci, col in enumerate(columns):
        cx = x_right - ci * pitch - size / 2
        for ri, ch in enumerate(col):
            cy = y_top + ri * size * 1.05
            if ch in "、。":
                p.drawText(QPointF(cx + size * 0.1, cy + size * 0.35), ch)
                continue
            if ch in rotate:
                p.save()
                p.translate(cx, cy + size / 2)
                p.rotate(90)
                p.drawText(QPointF(-fm.horizontalAdvance(ch) / 2, fm.ascent() / 2 - 2), ch)
                p.restore()
                continue
            p.drawText(QPointF(cx - fm.horizontalAdvance(ch) / 2, cy + fm.ascent()), ch)


def manga_page() -> QImage:
    rnd = random.Random(3)
    img, p = new_image(900, 1200, "#ffffff")
    p.setPen(QPen(QColor("#000"), 5))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(20, 20, 860, 560))
    p.drawRect(QRectF(20, 600, 420, 580))
    p.drawRect(QRectF(460, 600, 420, 580))
    # screentone panel
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#000"))
    for yy in range(610, 1175, 7):
        for xx in range(470, 875, 7):
            r = 1.0 + 1.4 * (yy - 600) / 580
            p.drawEllipse(QPointF(xx + (3 if (yy // 7) % 2 else 0), yy), r, r)
    # some line art
    p.setPen(QPen(QColor("#000"), 2))
    for _ in range(70):
        x, y = rnd.uniform(40, 860), rnd.uniform(40, 560)
        a = rnd.uniform(0, math.pi * 2)
        p.drawLine(QPointF(x, y), QPointF(x + 80 * math.cos(a), y + 80 * math.sin(a)))
    jf = font(JP_FONT, 30, QFont.Weight.DemiBold)
    bubbles = [
        (QRectF(560, 60, 260, 330), ["なんで…", "ここにいるの？"], 820 - 70, 110),
        (QRectF(80, 650, 300, 380), ["待って！", "まだ話は", "終わってない"], 380 - 80, 720),
        (QRectF(560, 700, 220, 300), ["本当に", "行くの？"], 780 - 70, 760),
    ]
    for rect, cols, xr, yt in bubbles:
        p.setPen(QPen(QColor("#000"), 3))
        p.setBrush(QColor("#fff"))
        p.drawEllipse(rect)
        p.setPen(QColor("#000"))
        vertical_text(p, xr, yt, cols, jf, 46)
    # horizontal caption box
    p.setPen(QPen(QColor("#000"), 2))
    p.setBrush(QColor("#fff"))
    p.drawRect(QRectF(40, 40, 330, 54))
    p.setPen(QColor("#000"))
    p.setFont(font(JP_FONT, 24))
    p.drawText(QPointF(56, 76), "その日、町は静かだった。")
    p.end()
    return img


ARTICLE = [
    ("h2", "Why tracking matters"),
    ("p", "Most small teams start by keeping tasks in a shared document. That works until the list grows "
          "past a few dozen items, at which point nobody can tell what is blocked, what is finished and who "
          "is responsible for the next step. A lightweight tracker solves this without adding a heavy process."),
    ("p", "In this guide you will create your first board, invite your teammates and set up automatic "
          "reminders. The whole setup takes about ten minutes and you can undo every step later."),
    ("h2", "Before you begin"),
    ("li", "An account with permission to create projects"),
    ("li", "The email addresses of the people you want to invite"),
    ("li", "A rough list of the work your team is doing this month"),
    ("h2", "Create your first board"),
    ("p", "Open the dashboard and select New board in the top right corner. Give the board a short name that "
          "everyone will recognise, such as the name of your team or the product you are building."),
    ("code", "tracker init --board \"Website redesign\" --template kanban"),
    ("p", "The template adds three columns: To do, In progress and Done. You can rename them or add more "
          "columns at any time from the board settings."),
]


def web_article() -> QImage:
    """A dense 1080p documentation page: nav bar, sidebars, headings, paragraphs, list, code."""
    W, H = 1920, 1080
    img, p = new_image(W, H, "#ffffff")
    p.fillRect(QRectF(0, 0, W, 56), QColor("#1f2937"))
    p.setPen(QColor("#ffffff"))
    p.setFont(font(UI_FONT, 20, QFont.Weight.Bold))
    p.drawText(QPointF(32, 36), "Lighthouse")
    p.setFont(font(UI_FONT, 15))
    p.setPen(QColor("#d1d5db"))
    x = 220
    for item in ["Product", "Pricing", "Documentation", "Community", "Blog"]:
        p.drawText(QPointF(x, 34), item)
        x += p.fontMetrics().horizontalAdvance(item) + 36
    p.setPen(QColor("#ffffff"))
    p.drawText(QPointF(W - 200, 34), "Sign in")
    p.fillRect(QRectF(W - 120, 12, 96, 32), QColor("#2563eb"))
    p.drawText(QRectF(W - 120, 12, 96, 32), Qt.AlignmentFlag.AlignCenter, "Get started")

    # left table of contents
    p.fillRect(QRectF(0, 56, 300, H - 56), QColor("#f9fafb"))
    p.setPen(QColor("#6b7280"))
    p.setFont(font(UI_FONT, 13, QFont.Weight.DemiBold))
    p.drawText(QPointF(32, 100), "GETTING STARTED")
    p.setFont(font(UI_FONT, 15))
    y = 136
    for i, item in enumerate(["Introduction", "Quick start", "Create a board", "Invite your team",
                              "Reminders", "Keyboard shortcuts", "Import from a spreadsheet",
                              "Frequently asked questions"]):
        if i == 2:
            p.fillRect(QRectF(16, y - 22, 268, 32), QColor("#e0e7ff"))
            p.setPen(QColor("#3730a3"))
        else:
            p.setPen(QColor("#374151"))
        p.drawText(QPointF(32, y), item)
        y += 40

    # main column
    x0, width = 380, 980
    p.setPen(QColor("#111827"))
    p.setFont(font(UI_FONT, 36, QFont.Weight.Bold))
    p.drawText(QPointF(x0, 124), "Getting started with Lighthouse")
    p.setPen(QColor("#6b7280"))
    p.setFont(font(UI_FONT, 14))
    p.drawText(QPointF(x0, 156), "Updated 3 days ago · 6 min read")
    y = 200
    for kind, text in ARTICLE:
        if kind == "h2":
            y += 14
            p.setPen(QColor("#111827"))
            p.setFont(font(UI_FONT, 24, QFont.Weight.DemiBold))
            p.drawText(QPointF(x0, y + 20), text)
            y += 44
        elif kind == "p":
            p.setPen(QColor("#374151"))
            p.setFont(font(UI_FONT, 16))
            y = paragraph(p, x0, y + 16, width, text, 26) + 10
        elif kind == "li":
            p.setPen(QColor("#374151"))
            p.setFont(font(UI_FONT, 16))
            p.setBrush(QColor("#374151"))
            p.drawEllipse(QPointF(x0 + 8, y + 10), 3, 3)
            p.drawText(QPointF(x0 + 24, y + 16), text)
            y += 28
        elif kind == "code":
            p.fillRect(QRectF(x0, y + 4, width, 44), QColor("#f3f4f6"))
            p.setPen(QColor("#be185d"))
            p.setFont(font("Consolas", 15))
            p.drawText(QPointF(x0 + 16, y + 32), text)
            y += 60

    # right sidebar
    rx = 1420
    p.setPen(QColor("#111827"))
    p.setFont(font(UI_FONT, 16, QFont.Weight.DemiBold))
    p.drawText(QPointF(rx, 110), "On this page")
    p.setFont(font(UI_FONT, 14))
    y = 142
    for item in ["Why tracking matters", "Before you begin", "Create your first board", "Next steps"]:
        p.setPen(QColor("#2563eb"))
        p.drawText(QPointF(rx, y), item)
        y += 30
    card = QRectF(rx, 300, 440, 150)
    p.setPen(QPen(QColor("#e5e7eb"), 1))
    p.setBrush(QColor("#eff6ff"))
    p.drawRoundedRect(card, 10, 10)
    p.setPen(QColor("#1e3a8a"))
    p.setFont(font(UI_FONT, 16, QFont.Weight.DemiBold))
    p.drawText(QPointF(rx + 20, 334), "Need help?")
    p.setPen(QColor("#1e40af"))
    p.setFont(font(UI_FONT, 14))
    paragraph(p, rx + 20, 362, 400, "Our support team answers most questions within one business day. "
                                    "You can also ask the community forum.", 22)
    p.end()
    return img


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "samples")
    out.mkdir(parents=True, exist_ok=True)
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)  # noqa: F841
    samples = {
        "ui_light.png": ui_window(dark=False),
        "ui_dark.png": ui_window(dark=True),
        "game_en.png": game_dialog("en"),
        "game_ja.png": game_dialog("ja"),
        "manga_ja.png": manga_page(),
        "web_en.png": web_article(),
    }
    for name, img in samples.items():
        path = out / name
        img.save(str(path))
        print("wrote", path)


if __name__ == "__main__":
    main()
