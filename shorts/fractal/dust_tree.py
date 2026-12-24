"""Diffusion-limited aggregation: dust wanders at random and sticks where it first touches.

The recorded paths of the grains are the ones on screen. The tips catch most of
the dust, so the crystal keeps branching.
"""
from functools import lru_cache

import numpy as np
from numba import njit

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BAR, N = "dust_tree", 28.0, 3.5, 6000
R = 440.0
TAIL = 150                                # steps of the walk kept before each landing
STEP = BAR / 16
FLY = 2.6                                 # seconds a grain is visible before it lands
CHORDS = [(41, [57, 60, 65, 69]), (43, [55, 59, 62, 67]), (45, [57, 60, 64, 69]), (48, [55, 60, 64, 67])]


@njit(cache=True)
def grow(n, tail, seed):
    np.random.seed(seed)
    P, up, path = np.zeros((n, 2)), np.zeros(n, np.int64), np.zeros((n, tail, 2), np.float32)
    G = 700
    grid = -np.ones((G, G, 4), np.int64)
    grid[G // 2, G // 2, 0] = 0
    far = 0.0
    ring = np.zeros((tail, 2))
    for k in range(1, n):
        a = np.random.random() * 2 * np.pi
        born = far + 6
        x, y, c = born * np.cos(a), born * np.sin(a), 0
        ring[:] = np.array([x, y])
        while True:
            r = np.sqrt(x * x + y * y)
            s = r - far - 2 if r > far + 5 else 1.0
            a = np.random.random() * 2 * np.pi
            x, y = x + s * np.cos(a), y + s * np.sin(a)
            if x * x + y * y > (3 * far + 60) ** 2:
                a = np.random.random() * 2 * np.pi
                x, y, c = born * np.cos(a), born * np.sin(a), 0
                ring[:] = np.array([x, y])
                continue
            ring[c % tail] = np.array([x, y])
            c += 1
            i, j, hit, best = int(y + G / 2), int(x + G / 2), -1, 1.0
            if 1 <= i < G - 1 and 1 <= j < G - 1:
                for p in range(i - 1, i + 2):
                    for q in range(j - 1, j + 2):
                        for l in range(4):
                            m = grid[p, q, l]
                            if m >= 0:
                                d = (P[m, 0] - x) ** 2 + (P[m, 1] - y) ** 2
                                if d < best:
                                    best, hit = d, m
            if hit >= 0:
                d = np.sqrt(best) + 1e-9     # rest exactly one grain apart
                x, y = P[hit, 0] + (x - P[hit, 0]) / d, P[hit, 1] + (y - P[hit, 1]) / d
                P[k] = np.array([x, y])
                up[k] = hit
                for l in range(4):
                    if grid[int(y + G / 2), int(x + G / 2), l] < 0:
                        grid[int(y + G / 2), int(x + G / 2), l] = k
                        break
                far = max(far, np.sqrt(x * x + y * y))
                for l in range(tail):
                    path[k, l] = ring[(c + l) % tail]
                path[k, tail - 1] = np.array([x, y])
                break
    return P, up, path


@lru_cache(None)
def crystal():
    def spread(P):                         # how evenly the tips reach out in all directions
        a, r = np.angle(P[:, 0] + 1j * P[:, 1]), np.hypot(*P.T)
        return np.mean([r[(a >= q) & (a < q + np.pi / 6)].max() for q in np.arange(-6, 6) * np.pi / 6]) / r.max()

    P, up, path = max((grow(N, TAIL, s) for s in range(12)), key=lambda g: spread(g[0]))
    far = np.maximum.accumulate(np.hypot(*P.T))
    s = far.max()
    # The radius grows at a steady pace; landings are grouped on the sixteenth notes.
    k = np.arange(N) / N
    b = k ** .62 * DUR / STEP
    born = (np.floor(b) + .7 * (b % 1)) * STEP
    # Smooth each recorded walk a little and stretch it, so the drift can be followed.
    w = np.hanning(17)
    w /= w.sum()
    pad = np.concatenate([np.repeat(path[:, :1], 8, 1), path, np.repeat(path[:, -1:], 8, 1)], 1)
    sm = sum(w[i] * pad[:, i:i + TAIL] for i in range(17))
    e = np.linspace(0, 1, TAIL)[None, :, None] ** 6
    sm = sm * (1 - e) + path * e
    away = P / np.maximum(1e-6, np.hypot(*P.T))[:, None]
    sm = P[:, None] + (sm - P[:, None]) * 2.2 + away[:, None] * (np.linspace(1, 0, TAIL)[None, :, None] ** 1.5 * 14)
    size = np.ones(N)
    for i in range(N - 1, 0, -1):
        size[up[i]] += size[i]
    deep = np.zeros(N)
    for i in range(1, N):
        deep[i] = deep[up[i]] + 1
    return P / s * R, up, born, sm / s * R, np.log(size) / np.log(N), deep


def labels(t):
    return "Random dust", "builds a crystal", "GRAINS CAUGHT", f"{int((crystal()[2] <= t).sum()):,}", t / DUR


def turn(x, y, t):
    a = 2 * np.pi * t / DUR
    return C.CX + x * np.cos(a) - y * np.sin(a), C.CY + x * np.sin(a) + y * np.cos(a)


def frame(t):
    img = C.blank()
    # The finished crystal blows away outwards while the next one starts in its centre.
    for T in ((t + DUR, t) if t < 3.6 else (t,)):
        run(img, T, t)
    if t > DUR - FLY:                      # grains already on their way to the next crystal
        fly(img, t - DUR, t)
    return img


def fly(img, T, t):
    P, up, born, path, thick, deep = crystal()
    ago = born - T
    i = np.nonzero((ago > 0) & (ago < FLY))[0]
    if not len(i):
        return
    q = (1 - ago[i] / FLY) * (TAIL - 1)
    a = q.astype(int)
    f = (q - a)[:, None]
    p = path[i, a] * (1 - f) + path[i, np.minimum(a + 1, TAIL - 1)] * f
    x, y = turn(p[:, 0], p[:, 1], t)
    C.dots(img, x, y, np.full(len(i), 1.9), C.mix(np.zeros(len(i))), np.clip((FLY - ago[i]) / .8, 0, 1) * .62)


def run(img, T, t):
    P, up, born, path, thick, deep = crystal()
    fly(img, T, t)
    age = T - born
    i = np.nonzero(age >= 0)[0]
    rad = np.hypot(*P.T)
    gone = np.clip((T - DUR - .05 - 1.7 * rad / R) / 1.6, 0, 1)
    pull = 1 + 1.3 * gone ** 2
    sway = .9 * gone ** 1.5
    px, py = P[:, 0] * pull, P[:, 1] * pull
    px, py = px * np.cos(sway) - py * np.sin(sway), px * np.sin(sway) + py * np.cos(sway)
    x, y = turn(px, py, t)
    # Light runs from the seed to the tips.
    w = (deep / 130 - t / BAR * 2) % 1
    g = np.maximum(np.exp(-np.maximum(0, age) / .5), .9 * np.exp(-(w - .5) ** 2 / .006))
    a = (1 - gone) ** 1.5
    j = up
    k = i[gone[i] < .05]
    C.lines(img, x[j[k]], y[j[k]], x[k], y[k], 1.0 + 2.6 * thick[k] ** 1.5, C.mix(g[k]), (.42 + .3 * thick[k] + .5 * g[k]).clip(0, 1))
    C.dots(img, x[i], y[i], 1.9 + 1.6 * np.exp(-age[i] / .12) + .8 * g[i], C.mix(g[i]), (.55 + .45 * g[i]) * a[i])


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4)
    P, up, born, *_ = crystal()
    rng = np.random.default_rng(2)
    for n in range(int(round(DUR / STEP))):
        here = np.nonzero((born >= n * STEP - 1e-9) & (born < (n + 1) * STEP - 1e-9))[0]
        if not len(here):
            continue
        k = here[0]
        x, y = turn(P[k, 0], P[k, 1], n * STEP)
        ch = CHORDS[int(n * STEP / BAR + 1e-9) % 4][1]
        lvl = int(np.clip((C.CY + R - y) / (2 * R) * 8, 0, 7))
        m.add(S.kalimba(ch[lvl % 4] + 12 * (lvl // 4)), n * STEP, .42 if n % 4 == 0 else .27, float((x - C.CX) / R) * .8, .5)
        for q in here[1::9]:
            m.add(S.wood(1500 + 900 * rng.random()), born[q], .03, rng.uniform(-.8, .8), .4)
    m.add(S.hiss(2.6, 1200, 7000) * np.exp(-np.arange(int(2.6 * S.SR)) / S.SR / .7), 0, .4, 0, .5)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
