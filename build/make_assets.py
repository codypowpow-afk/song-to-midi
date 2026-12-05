"""Generate the app icon (.ico) and the PyInstaller splash image with Qt (no extra deps)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPen  # noqa: E402

here = Path(__file__).resolve().parent
app = QGuiApplication(sys.argv)


def draw_logo(p, size):
    s = size
    g = QLinearGradient(0, 0, s, s)
    g.setColorAt(0, QColor(47, 111, 222))
    g.setColorAt(1, QColor(126, 64, 210))
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(g)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(0, 0, s, s), s * 0.2, s * 0.2)
    # waveform on the left turning into piano-roll blocks on the right
    pen = QPen(QColor(255, 255, 255), max(1.0, s * 0.045))
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    import math
    pts = []
    for i in range(40):
        x = s * (0.12 + 0.36 * i / 39)
        y = s * 0.5 + math.sin(i / 39 * math.pi * 4) * s * 0.2 * (1 - i / 60)
        pts.append(QPointF(x, y))
    for a, b in zip(pts[:-1], pts[1:]):
        p.drawLine(a, b)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255))
    for x, y, w in ((0.55, 0.28, 0.16), (0.62, 0.45, 0.22), (0.56, 0.62, 0.12), (0.72, 0.70, 0.14)):
        p.drawRoundedRect(QRectF(s * x, s * y, s * w, s * 0.09), s * 0.03, s * 0.03)


img = QImage(256, 256, QImage.Format_ARGB32)
img.fill(Qt.transparent)
p = QPainter(img)
draw_logo(p, 256)
p.end()
img.save(str(here / "icon.png"))
img.save(str(here / "icon.ico"))

sp = QImage(520, 260, QImage.Format_RGB32)
sp.fill(QColor(24, 28, 36))
p = QPainter(sp)
p.setRenderHint(QPainter.Antialiasing)
p.translate(30, 65)
draw_logo(p, 130)
p.resetTransform()
p.setPen(QColor(235, 240, 250))
f = QFont("Segoe UI", 26, QFont.Bold)
p.setFont(f)
p.drawText(190, 120, "Song to MIDI")
p.setFont(QFont("Segoe UI", 11))
p.setPen(QColor(170, 182, 205))
p.drawText(192, 150, "Stem separation + multi-part transcription")
p.drawText(192, 215, "Loading audio models…")
p.end()
sp.save(str(here / "splash.png"))
print("assets written to", here)
