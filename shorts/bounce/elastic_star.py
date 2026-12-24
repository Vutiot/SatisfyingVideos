"""One ball in a round billiard. Every point it touches stays tied to it by a thread.

In a circle each bounce turns the ball by the same angle: here 27/64 of a turn,
so the bounces fall exactly on the beat and the path closes after 64 of them.
"""
import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, N, K = "elastic_star", 28.0, 64, 27
STEP = DUR / N
R, BALL = 440.0, 17.0
A = -np.pi / 2 + 2 * np.pi * K * np.arange(N) / N
PX, PY = C.CX + R * np.cos(A), C.CY + R * np.sin(A)
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]


def ball(t):
    b = (t / STEP) % N
    i = int(b)
    f = b - i
    k = (R - BALL) / R
    x, y = PX[i] + (PX[(i + 1) % N] - PX[i]) * f, PY[i] + (PY[(i + 1) % N] - PY[i]) * f
    return C.CX + (x - C.CX) * k, C.CY + (y - C.CY) * k


def labels(t):
    return "It never lets go", "of a place it touched", "BOUNCES", str(int(t / STEP + 1e-9) + 1), t / DUR


def frame(t):
    img = C.blank()
    x, y = ball(t)
    b = t / STEP
    age = (b - np.arange(N)) % N * STEP     # seconds since each point was touched
    fresh = np.exp(-age / .45)
    left = np.clip((DUR - age) / 1.2, 0, 1)
    # Threads swing like strings after each bounce.
    s = np.linspace(0, 1, 15)
    d = (b % 1) * STEP
    dx, dy = x - PX, y - PY
    L = np.hypot(dx, dy) + 1e-6
    amp = (9 * np.exp(-d / .12) * np.sin(d * 60) + 16 * fresh * np.sin(age * 45)) * np.minimum(1, L / 200)
    bow = np.sin(np.pi * s)[None] * amp[:, None]
    X = PX[:, None] + dx[:, None] * s - dy[:, None] / L[:, None] * bow
    Y = PY[:, None] + dy[:, None] * s + dx[:, None] / L[:, None] * bow
    q = lambda v: np.repeat(v, 14)
    old = np.exp(-age / 11)
    C.lines(img, X[:, :-1].ravel(), Y[:, :-1].ravel(), X[:, 1:].ravel(), Y[:, 1:].ravel(), q(.75 + 1.7 * fresh), C.mix(q(fresh)), q((.16 + .40 * old + .5 * fresh) * left).clip(0, 1))
    a = np.linspace(0, 2 * np.pi, 361)
    i = int(b)
    e = np.zeros(361)
    for j in range(3):                     # a wave runs round the wall from the last bounces
        u = (b - (i - j)) * STEP
        off = np.abs((a - A[(i - j) % N] + np.pi) % (2 * np.pi) - np.pi)
        e = np.maximum(e, np.exp(-u / .30) * np.exp(-((off - 2.4 * u) / .13) ** 2))
    r = R + 6 + 7 * e
    wx, wy = C.CX + r * np.cos(a), C.CY + r * np.sin(a)
    C.lines(img, wx[:-1], wy[:-1], wx[1:], wy[1:], 1.6 + 2.4 * e[1:], C.mix(e[1:]), .5 + .5 * e[1:])
    C.dots(img, PX, PY, 3.6 + 7 * fresh, C.mix(np.maximum(.55, fresh)), (.45 + .55 * fresh) * left)
    p = np.array([ball(t - k / 240) for k in range(30)])
    f = 1 - np.arange(30) / 30
    C.lines(img, p[1:, 0], p[1:, 1], p[:-1, 0], p[:-1, 1], 1 + (BALL - 5) * f[:-1] ** 1.6, C.mix(np.ones(29)), .5 * f[:-1] ** 1.6)
    C.dots(img, np.array([x]), np.array([y]), np.array([BALL + 3 * np.exp(-d / .06)]), C.mix(0), np.ones(1))
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, 3.5, CHORDS, .875)
    for i in range(N):
        ch = CHORDS[i // 8 % 4][1]
        # High on the wall is a high note.
        v = int(np.clip((1 - np.sin(A[i])) / 2 * 8, 0, 7))
        n = ch[v % 4] + 12 * (v // 4)
        p = float(np.cos(A[i])) * .8
        m.add(S.marimba(n), i * STEP, .85 if i % 2 == 0 else .62, p, .35)
        m.add(S.pluck(n + 12, .5), i * STEP, .30, p, .5)
        m.add(S.pluck(ch[(i * 3) % 4], .35), (i + .5) * STEP, .16, -p, .5)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
