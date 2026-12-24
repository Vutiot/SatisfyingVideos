"""Invasion percolation: gold always enters the weakest neighbouring pore.

Nothing is tuned, yet the shape is a fractal. It advances in bursts: one strong
pore holds everything back, then a whole region behind it gives way.
"""
import heapq
from functools import lru_cache

import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BAR = "invasion", 28.0, 3.5
A, R = 12.4, 452.0                        # pore spacing, radius of the field
GROW, STEP = 28.0, BAR / 16
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (38, [57, 62, 65, 69]), (43, [55, 59, 62, 67])]
NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]


@lru_cache(None)
def flow():
    n = int(R / A * 1.3)
    pt = {}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = A * (i + j / 2), A * j * np.sqrt(3) / 2
            if x * x + y * y < R * R:
                pt[i, j] = len(pt)
    P = np.array([(A * (i + j / 2), A * j * np.sqrt(3) / 2) for i, j in pt])
    best = None
    for seed in range(40):                 # the run whose cluster is the most evenly spread
        w = np.random.default_rng(seed).random(len(pt))
        order, par, thr, heap, seen = [], [], [], [(0.0, (0, 0), -1)], {(0, 0)}
        while heap and len(order) < 2300:
            v, c, p = heapq.heappop(heap)
            k = pt[c]
            order.append(k)
            par.append(p)
            thr.append(v)
            for d in NB:
                q = c[0] + d[0], c[1] + d[1]
                if q in pt and q not in seen:
                    seen.add(q)
                    heapq.heappush(heap, (w[pt[q]], q, k))
        off = np.linalg.norm(P[order].mean(0)) - .35 * np.linalg.norm(P[order], axis=1).mean()
        if best is None or off < best[0]:
            best = off, np.array(order), np.array(par), np.array(thr), w
    _, order, par, thr, w = best
    born = np.full(len(pt), 1e9)
    x = np.arange(len(order)) / len(order)
    s = x ** .66 * GROW / STEP             # the front keeps its pace as it gets longer
    f = s % 1
    born[order] = (np.floor(s) + .62 * f) * STEP
    up = np.zeros(len(pt), int)
    up[order] = np.where(par < 0, order, par)
    deep = np.zeros(len(pt))
    for k in order[1:]:
        deep[k] = deep[up[k]] + 1
    return P, w, born, up, deep, order


def labels(t):
    return "It always takes", "the weakest door", "PORES FILLED", f"{int((flow()[2] <= t).sum()):,}", t / DUR


def frame(t):
    img = C.blank()
    P, w, born, up, deep, order = flow()
    x, y = C.CX + P[:, 0], C.CY + P[:, 1]
    rad = np.hypot(*P.T)
    breathe = 1 + .9 * np.sin(rad / 38 - 2 * np.pi * t / BAR * 2)
    C.dots(img, x, y, .5 + 1.3 * (1 - w) * breathe, C.mix(0 * w), np.full(len(w), .46))
    # The last loop's gold drains from the spring outwards while the new one starts to grow.
    for T in ((t + DUR, t) if t < 4 else (t,)):
        run(img, x, y, rad, born, up, deep, T)
    return img


def run(img, x, y, rad, born, up, deep, t):
    age = t - born
    leave = np.clip((t - DUR - .05 - 2.9 * rad / R) / .5, 0, 1)
    on = np.clip(age / .16, 0, 1) * (1 - leave)
    i = np.nonzero(on > 0)[0]
    q = (deep[i] / 26 - t / BAR * 4) % 1.0                            # gold keeps running to the tips
    g = np.maximum(np.exp(-age[i] / .45), .95 * np.exp(-(q - .5) ** 2 / .012))
    pop = 1 + .8 * np.exp(-age[i] / .1)
    j = up[i]
    xe, ye = x[j] + (x[i] - x[j]) * on[i], y[j] + (y[i] - y[j]) * on[i]
    C.lines(img, x[j], y[j], xe, ye, 1.5 + 1.2 * g, C.mix(g), .40 + .55 * g)
    C.dots(img, xe, ye, (3.1 + 1.7 * g) * pop * on[i], C.mix(g), .62 + .38 * g)


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4)
    P, w, born, *_ = flow()
    rng = np.random.default_rng(1)
    for n in range(int(round(GROW / STEP))):
        here = np.nonzero((born >= n * STEP - 1e-9) & (born < (n + 1) * STEP - 1e-9))[0]
        if not len(here):
            continue
        ch = CHORDS[int(n * STEP / BAR + 1e-9) % 4][1]
        c = P[here].mean(0)
        # High on screen is high in pitch, left and right are where they look.
        lvl = int(np.clip((R * .8 - c[1]) / (1.6 * R) * 8, 0, 7))
        m.add(S.kalimba(ch[lvl % 4] + 12 * (lvl // 4)), n * STEP, .30 + .2 * (n % 4 == 0), float(np.clip(c[0] / R, -.8, .8)), .45)
        for k in here[:: max(1, len(here) // 3)]:
            m.add(S.wood(700 + 500 * rng.random()), born[k], .05, float(P[k, 0] / R) * .8, .4)
    for i in range(12):                    # the old gold drains away
        ch = CHORDS[0][1]
        m.add(S.kalimba(ch[3 - i % 4] + 24 - 12 * (i // 4)), i * STEP, .30 - .015 * i, .6 * (-1) ** i, .6)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
