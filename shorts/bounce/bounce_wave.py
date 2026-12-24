"""Eleven balls bounce on one line, each a little more often than the one before.

A ball that takes T seconds between two bounces rises to g T^2 / 8. In 28 s
they bounce 14, 15, ... 24 times, so they all land together once per loop.
"""
import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR = "bounce_wave", 28.0
N = np.arange(14, 25)
T = DUR / N
FLOOR, HIGH, R = 1330.0, 880.0, 20.0
H = HIGH * (T / T[0]) ** 2
X = C.CX + (np.arange(len(N)) - 5) * 82.0
NOTE = [57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81]


def height(t):
    u = (t / T) % 1
    return 4 * H * u * (1 - u)


def labels(t):
    left = DUR - t
    return "Eleven balls,", "one landing together", "ALL LAND IN", f"{left:.1f} s", t / DUR


def frame(t):
    img = C.blank()
    ago = (t % T)
    hit = np.exp(-ago / .16)
    # The line bends under each landing.
    x = np.linspace(90, 990, 181)
    y = np.full(len(x), FLOOR + R + 4)
    g = np.zeros(len(x))
    for i in range(len(N)):
        w = np.exp(-((x - X[i]) / 34) ** 2)
        y += 15 * w * np.exp(-ago[i] / .11) * np.cos(ago[i] * 38)
        g = np.maximum(g, w * np.exp(-ago[i] / .30))
    C.lines(img, x[:-1], y[:-1], x[1:], y[1:], 1.6 + 1.6 * g[1:], C.mix(g[1:]), .42 + .58 * g[1:])
    for i in range(len(N)):
        s = np.linspace(0, .34, 24)
        h = 4 * H[i] * ((t - s) / T[i] % 1) * (1 - (t - s) / T[i] % 1)
        f = 1 - s / .34
        C.lines(img, np.full(23, X[i]), FLOOR - h[1:], np.full(23, X[i]), FLOOR - h[:-1], 1 + 11 * f[:-1] ** 1.5, C.mix(np.full(23, hit[i])), .34 * f[:-1] ** 1.6)
        # Faint mark at the top of its flight: the marks draw a curve across the eleven balls.
        C.lines(img, *(np.array([v]) for v in (X[i] - 13, FLOOR - H[i] - R - 8, X[i] + 13, FLOOR - H[i] - R - 8, 1.3)), C.mix(1), np.array([.25 + .6 * np.exp(-abs((t / T[i]) % 1 - .5) * T[i] / .12)]))
    C.dots(img, X, FLOOR - height(t), R * (1 + .16 * hit), C.mix(hit * 1.0), np.ones(len(N)))
    k = np.nonzero(ago < .6)[0]
    if len(k):                             # little sparks fly from the landing
        a = np.linspace(.35, np.pi - .35, 7)
        d = ago[k][:, None]
        sx = X[k][:, None] + np.cos(a) * 170 * d * (1 + .3 * np.sin(k[:, None] * 3 + np.arange(7)))
        sy = FLOOR + R - np.sin(a) * 250 * d + 520 * d * d
        C.dots(img, sx.ravel(), sy.ravel(), np.full(sx.size, 2.2), C.mix(np.ones(sx.size)), np.repeat((1 - ago[k] / .6) ** 1.5, 7))
    return img


def audio(path):
    m = S.Mix(DUR)
    for i, (root, ch) in enumerate([(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 60, 62])] * 2):
        m.add(S.pad(ch, 3.5), i * 3.5, .42, 0, .5)
        m.add(S.bass(root, 2.6), i * 3.5, .42, 0, .05)
    for i, n in enumerate(N):
        for k in range(n):
            p = (i - 5) / 6.5
            m.add(S.marimba(NOTE[i]), k * T[i], .62, p, .35)
            m.add(S.wood(700 + 60 * i), k * T[i], .10, p, .3)
    m.add(S.thud(48, 1.7), 0, 1.0, 0, .4)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
