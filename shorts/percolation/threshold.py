"""Bond percolation: bonds of a square grid open one by one, in random order.

At exactly one half the small islands join and one of them suddenly crosses the
whole field. The share of open bonds rises and falls twice per loop.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, M = "threshold", 28.0, 34
A = 890.0 / (M - 1)
CHORDS = [(45, [57, 60, 64, 69]), (43, [55, 59, 62, 67]), (41, [57, 60, 65, 69]), (38, [57, 62, 65, 69])]
BAR = 3.5
_r = np.random.default_rng(12)
_id = np.arange(M * M).reshape(M, M)
E0 = np.r_[_id[:, :-1].ravel(), _id[:-1].ravel()]
E1 = np.r_[_id[:, 1:].ravel(), _id[1:].ravel()]
GY, GX = np.divmod(np.arange(M * M), M)
GX, GY = C.CX + (GX - (M - 1) / 2) * A, C.CY + (GY - (M - 1) / 2) * A
_o = _r.permutation(len(E0)) / len(E0)
_p = _o.copy()                            # second half: same first doors, then a new order
_p[_o > .225] = _r.permutation(_o[_o > .225])
U = np.stack([_o, _p])
SOFT = .022                               # share of the sweep during which a bond grows


def share(t):
    """Open share: up and down once per half loop, lingering around one half."""
    u = (t % (DUR / 2)) / (DUR / 2)
    v = 1 - abs(2 * u - 1)
    v = .5 - .5 * np.cos(np.pi * v)
    return .22 + .50 * v


@lru_cache(None)
def track():
    n = int(DUR * 60)
    gold, big = np.zeros((n, M * M), np.float32), np.zeros(n)
    cur, prev = np.zeros(M * M, np.float32), np.zeros(M * M, bool)
    for f in range(-60, n):
        t = f / 60 % DUR
        k = U[int(t / (DUR / 2))] < share(t) - SOFT
        _, lab = connected_components(coo_matrix((np.ones(k.sum()), (E0[k], E1[k])), (M * M, M * M)), directed=False)
        cnt = np.bincount(lab)
        prev = lab == (cnt + .3 * np.bincount(lab, prev, len(cnt))).argmax()
        # The gold runs along the newly joined island instead of switching on at once.
        d = np.zeros(M * M)
        np.maximum.at(d, E0[k], cur[E1[k]])
        np.maximum.at(d, E1[k], cur[E0[k]])
        if cur[prev].max() < .4:
            cur[np.nonzero(prev)[0][0]] = 1
        goal = np.where(prev & ((d > .3) | (cur > .3)), 1, 0)
        cur = cur + (goal - cur) * np.where(goal > cur, .42, .10)
        if f >= 0:
            gold[f], big[f] = cur, cnt.max() / M / M
    return gold, big


def labels(t):
    return "Half the doors open,", "suddenly a way through", "DOORS OPEN", f"{100 * share(t):.0f} %", t / DUR


def frame(t):
    img = C.blank()
    g = track()[0][int(round(t * 60)) % int(DUR * 60)]
    flow = np.hypot(GX - C.CX, GY - C.CY) / 260 - 2 * t / BAR           # light runs outwards through the gold
    lit = .30 + .70 * (.5 + .5 * np.cos(2 * np.pi * flow)) ** 1.5
    k = np.clip((share(t) - U[int(t / (DUR / 2))]) / SOFT, 0, 1)
    # A slow swell passes through the whole grid.
    w = 2 * np.pi * t / BAR
    x = GX + 6.5 * np.sin(GY / 120 - w) + 3 * np.sin(GX / 90 + w)
    y = GY + 6.5 * np.sin(GX / 120 + w)
    C.dots(img, x, y, 1.6 + 1.3 * g, C.mix(g * lit), .32 + .6 * g * lit)
    i = np.nonzero(k > 0)[0]
    a, b, e = E0[i], E1[i], C.ease(k[i])
    mx, my = (x[a] + x[b]) / 2, (y[a] + y[b]) / 2
    # A door swings open around its middle.
    th = (1 - e) * np.pi / 2
    dx, dy = (x[b] - x[a]) / 2 * (.35 + .65 * e), (y[b] - y[a]) / 2 * (.35 + .65 * e)
    ux, uy = dx * np.cos(th) - dy * np.sin(th), dx * np.sin(th) + dy * np.cos(th)
    q = np.minimum(g[a], g[b]) * e
    ql = q * (lit[a] + lit[b]) / 2
    young = np.exp(-(k[i] - .5) ** 2 / .06) * (k[i] < 1)
    C.lines(img, mx - ux, my - uy, mx + ux, my + uy, 1.6 + 2.2 * ql + .9 * young, C.mix(np.maximum(ql, young * .7)), .36 + .6 * ql + .3 * young)
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4)
    big = track()[1]
    step = BAR / 16
    rng = np.random.default_rng(3)
    for n in range(int(round(DUR / step))):
        t = n * step
        ch = CHORDS[int(t / BAR + 1e-9) % 4][1]
        b = big[int(t * 60)]
        lvl = int(b * 8) + n % 3
        m.add(S.pluck(ch[lvl % 4] + 12 * (lvl // 4), .4), t, (.16 + .42 * b) * (1.3 if n % 4 == 0 else 1), .7 * np.sin(n * 2.1), .45)
        for _ in range(2):
            m.add(S.wood(650 + 700 * rng.random()), t + rng.random() * step, .05, rng.uniform(-.8, .8), .4)
    s = np.array([share(i / 60) for i in range(int(DUR * 60))])
    for f in np.nonzero((s[:-1] < .5) & (s[1:] >= .5))[0]:        # the way through opens
        t = round(f / 60 / step) * step
        m.add(S.thud(46, 1.7), t, .9, 0, .4)
        for q in range(4):
            m.add(S.bell(CHORDS[int(t / BAR + 1e-9) % 4][1][q] + 12), t + q * step / 2, .4, .4 * (q - 1.5), .6)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
