"""Continuum percolation (Gilbert's disc model): drifting dots link when they come close.

Every dot follows a closed path. The reach of the links breathes once per bar;
near the critical reach the scattered groups suddenly join into one.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BAR, N = "moving_dots", 28.0, 3.5, 300
R = 445.0
_r = np.random.default_rng(5)
_a = _r.random(N) * 2 * np.pi
_q = np.sqrt(_r.random(N)) * .93
HOME = np.stack([_q * np.cos(_a), _q * np.sin(_a)], 1)
SPIN = _r.choice([-1, 1], N)
F, PH, AM = _r.choice([2, 3, 4], (N, 2)), _r.random((N, 2)) * 2 * np.pi, .10 + .10 * _r.random((N, 2))
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]


def pos(t):
    w = 2 * np.pi * t / DUR
    p = HOME + AM * np.sin(F * w * SPIN[:, None] + PH)
    p = p / np.maximum(1, np.linalg.norm(p, axis=1) / .99)[:, None]
    c, s = np.cos(w), np.sin(w)
    return p @ np.array([[c, s], [-s, c]])


def reach(t):
    return .056 + .072 * (.5 - .5 * np.cos(2 * np.pi * t / BAR))


def groups(t):
    p = pos(t)
    e = cKDTree(p).query_pairs(.14, output_type="ndarray")
    d = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    k = d < reach(t)
    n, lab = connected_components(coo_matrix((np.ones(k.sum()), (e[k, 0], e[k, 1])), (N, N)), directed=False)
    return p, e[k], d[k], lab


@lru_cache(None)
def track():
    """Gold follows the biggest group, smoothed so that dots light up instead of flickering."""
    n = int(DUR * 60)
    g, big = np.zeros((n, N), np.float32), np.zeros(n)
    cur, prev = np.zeros(N, np.float32), np.zeros(N, bool)
    for f in range(-90, n):
        *_, lab = groups(f / 60 % DUR)
        cnt = np.bincount(lab)
        score = cnt + .35 * np.bincount(lab, prev)          # prefer the group that is already gold
        prev = lab == score.argmax()
        cur += (prev - cur) * np.where(prev, .16, .10)
        if f >= 0:
            g[f], big[f] = cur, cnt.max() / N
    return g, big


def labels(t):
    return "Come a little closer", "and everything connects", "BIGGEST GROUP", f"{100 * track()[1][int(round(t * 60)) % 1680]:.0f} %", t / DUR


def frame(t):
    img = C.blank()
    p, e, d, lab = groups(t)
    g = track()[0][int(round(t * 60)) % 1680]
    x, y = C.CX + R * p[:, 0], C.CY + R * p[:, 1]
    i, j = e[:, 0], e[:, 1]
    k = np.minimum(g[i], g[j])
    near = np.clip((reach(t) - d) / .02, 0, 1)
    C.lines(img, x[i], y[i], x[j], y[j], .8 + 1.0 * k, C.mix(k), near * (.34 + .5 * k))
    C.dots(img, x, y, 4.2 + 3.2 * g, C.mix(g), .62 + .38 * g)
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4)
    big = track()[1]
    step = BAR / 16
    for n in range(int(round(DUR / step))):
        t = n * step
        a, b = big[int(t * 60)], big[int((t + step) * 60) % len(big)]
        root, ch = CHORDS[int(t / BAR + 1e-9) % 4]
        # The more dots are connected, the higher and fuller the notes.
        lvl = int(b * 9)
        if n % 2 == 0 or b - a > .05:
            m.add(S.kalimba(ch[(lvl + n) % 4] + 12 * (lvl // 4)), t, .22 + .5 * b, .6 * np.sin(n * 1.7), .5)
        if b - a > .12:
            m.add(S.bell(ch[lvl % 4] + 24), t + step, .45, 0, .6)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
