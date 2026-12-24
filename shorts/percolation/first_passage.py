"""First-passage percolation: every road has a random delay; the fastest routes form rivers.

Dijkstra's shortest paths from four springs, one after the other. Each new wave
re-routes the whole network as it passes.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, N = "first_passage", 28.0, 5200
SEC = 7.0
R = 452.0
SPRINGS = [(0, 0), (.62, -.55), (-.72, .1), (.30, .74)]
CHORDS = [(38, [57, 62, 65, 69]), (46, [58, 62, 65, 70]), (41, [57, 60, 65, 69]), (36, [55, 60, 64, 67])]


@lru_cache(None)
def net():
    """Even random points in a disc, and for each spring: arrival time, parent, river size."""
    r = np.random.default_rng(8)
    pts = [np.zeros(2)]
    a = np.arange(N) * np.pi * (3 - np.sqrt(5))
    q = np.sqrt((np.arange(N) + .5) / N)
    p = np.stack([q * np.cos(a), q * np.sin(a)], 1) + r.normal(0, .0058, (N, 2))
    tri = Delaunay(p).simplices
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), 1), axis=0)
    d = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    e, d = e[d < .06], d[d < .06]
    w = d * (.25 + r.exponential(1, len(d)))
    g = coo_matrix((w, (e[:, 0], e[:, 1])), (N, N)).tocsr()
    out = []
    for s in SPRINGS:
        src = np.linalg.norm(p - np.array(s) * .92, axis=1).argmin()
        t, par = dijkstra(g, directed=False, indices=src, return_predecessors=True)
        size = np.ones(N)
        for i in np.argsort(-t):
            if par[i] >= 0:
                size[par[i]] += size[i]
        par[src] = src
        out.append((t / t.max(), par, size, src))
    return p, out


def labels(t):
    k = int(t / SEC + 1e-9)
    a = net()[1][k][0]
    return "Water always finds", "the fastest way", "PLACES REACHED", f"{int((a <= front(t - k * SEC)).sum()):,}", t / DUR


def front(u):
    """Position of the wave, 0..1.05, over one section; it surges on each beat."""
    b = u / SEC * 8
    s = np.floor(b)
    f = b - s
    return 1.06 * (s + .45 * f + .55 * C.ease(f * 1.25)) / 8


def frame(t):
    img = C.blank()
    p, trees = net()
    k = int(t / SEC + 1e-9)
    x, y = C.CX + R * p[:, 0], C.CY + R * p[:, 1]
    w = front(t - k * SEC)
    for (a, par, size, src), new in ((trees[k - 1], False), (trees[k], True)):
        # Parts of the old rivers dry up just ahead of the new wave.
        T = trees[k][0]
        vis = np.clip((w - T) / .012, 0, 1) if new else np.clip((T - w) / .03, 0, 1)
        far = a * 6.5 - t / SEC * 8      # pulses that run down every river
        pulse = np.exp(-((far % 1.0) - .5) ** 2 / .012)
        fresh = np.exp(-np.maximum(0, w + (0 if new else 1.06) - (T if new else a)) / .045)
        s = np.log(size) / np.log(N)
        gold = np.maximum(fresh, pulse * (.25 + .9 * s))
        i = np.nonzero(vis > 0)[0]
        j = par[i]
        v = vis[i]
        xe, ye = x[j] + (x[i] - x[j]) * (v if new else 1), y[j] + (y[i] - y[j]) * (v if new else 1)
        C.lines(img, x[j], y[j], xe, ye, (.45 + 4.6 * s[i] ** 1.7 + 1.1 * fresh[i] + .8 * pulse[i] * s[i]), C.mix(gold[i]),
                (.30 + .62 * s[i] ** .7 + .7 * gold[i]).clip(0, 1) * (1 if new else v))
        q, u = np.array([src]), (t - k * SEC) / .5          # one spring closes as the next one opens
        C.dots(img, x[q], y[q], np.array([(11 + 9 * np.exp(-((t / SEC * 8) % 1) / .2) * new) * (C.ease(u) if new else 1 - C.ease(u))]), C.mix(1), np.ones(1))
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, 3.5, CHORDS, SEC / 8)
    p, trees = net()
    step = SEC / 32
    for k, (a, *_) in enumerate(trees):
        hist = [int(((a > front(n * step)) & (a <= front((n + 1) * step))).sum()) for n in range(32)]
        root, ch = CHORDS[0]
        for n, h in enumerate(hist):
            t = k * SEC + n * step
            root, ch = CHORDS[int(t / 3.5 + 1e-9) % 4]
            if h < 12:
                continue
            here = (a > front(n * step)) & (a <= front((n + 1) * step))
            # Pitch climbs with the distance the water has covered.
            q = int(7 * n / 32)
            m.add(S.pluck(ch[(n * 3 + q) % 4] + 12 * (q // 3), .45), t, .16 + .36 * min(1, h / 260), float(p[here, 0].mean()), .5)
        m.add(S.bell(ch[0] + 12), k * SEC, .6, 0, .6)
        m.add(S.thud(46, 1.6), k * SEC, .7, 0, .4)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
