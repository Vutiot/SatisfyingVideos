"""Apollonian gasket: every gap between three circles holds another circle, for ever.

Seen from one tangent point the gasket is a strip of equal circles between two
lines. Sliding that strip and bending it back into a disc makes all the circles
flow and change size while they stay in contact. One circle passes per beat.
"""
from functools import lru_cache

import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BEAT = "endless_circles", 28.0, .875
R = 448.0
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]
DEEP = 1.9                                # viewpoint below the strip: ratio of the two big circles
NEST = 4


@lru_cache(None)
def strip():
    """Circles of one period (width 2) between the lines y = 0 and y = 2: centre x, y, radius, generation."""
    out = {}

    def inside(a, b, c, g):
        """Circle touching three touching circles; each is (curvature, curvature * centre)."""
        if g > 11:
            return
        k = a[0] + b[0] + c[0] + 2 * np.sqrt(max(0, a[0] * b[0] + b[0] * c[0] + c[0] * a[0]))
        # The gap circle and the outer one are the two Descartes solutions for the centre.
        s = a[1] + b[1] + c[1]
        q = 2 * np.sqrt(a[1] * b[1] + b[1] * c[1] + c[1] * a[1] + 0j)
        best = None
        for w in (s + q, s - q):
            z = w / k
            e = sum(abs(abs(z - o[1] / o[0]) - 1 / k - 1 / o[0]) for o in (a, b, c) if o[0] > 1e-9)
            e += sum(abs(abs(z.imag - o[2]) - 1 / k) for o in (a, b, c) if o[0] <= 1e-9)
            if best is None or e < best[0]:
                best = e, w
        if 1 / k < .0035:
            return
        n = (k, best[1], 0)
        z = best[1] / k
        out[(round(z.real, 6), round(z.imag, 6))] = (z.real, z.imag, 1 / k, g)
        inside(a, b, n, g + 1), inside(b, c, n, g + 1), inside(a, c, n, g + 1)

    A, B = (1.0, 0 + 1j, 0), (1.0, 2 + 1j, 0)
    # A line is a circle of curvature 0 whose "curvature times centre" is its unit normal.
    inside(A, B, (0.0, -1j, 0.0), 1)
    inside(A, B, (0.0, 1j, 2.0), 1)
    v = np.array(list(out.values()))
    return np.concatenate([[[0, 1, 1, 0]], v])


@lru_cache(None)
def row():
    s = strip()
    n = np.arange(-60, 61)
    v = np.repeat(s[None], len(n), 0)
    v[..., 0] += 2 * n[:, None]
    v = np.concatenate([v, np.broadcast_to(n[:, None, None], v.shape[:2] + (1,))], 2).reshape(-1, 5)
    d = np.hypot(v[:, 0], v[:, 1] + DEEP)
    return v[v[:, 2] * 2 * DEEP / np.maximum(1, d * d - v[:, 2] ** 2) * R > .6]


def bend(x, y, r):
    """Inversion about (0, -DEEP), scaled so that the line y = 0 becomes the unit circle."""
    y = y + DEEP
    k = 2 * DEEP / (x * x + y * y - r * r)
    return x * k, y * k - 1, r * k


IN = DEEP / (DEEP + 2)                    # radius of the circle that the line y = 2 becomes


def labels(t):
    return "There is always room", "for one more circle", "CIRCLES PASSED", str(int(t / BEAT + 1e-9)), t / DUR


def slide(t):
    b = t / BEAT
    f = b % 1
    return np.floor(b) + .62 * f + .38 * C.ease(f)


def frame(t):
    img = C.blank()
    v = row()
    s = slide(t)
    X, Y, Q, Wd, G, A, F = [], [], [], [], [], [], []
    ox, oy, scale, a0 = 0.0, 0.0, 1.0, 2 * np.pi * t / DUR
    for lvl in range(NEST):
        u = 2 * (s % 1) * (1 if lvl % 2 == 0 else -1)
        x, y, r = bend(v[:, 0] + u, v[:, 1], v[:, 2])
        px = r * scale * R
        k = px > .9
        c, d = np.cos(a0), np.sin(a0)
        x, y, r, px = x[k], y[k], r[k], px[k]
        gx, gy = ox + scale * (x * c - y * d), oy + scale * (x * d + y * c)
        # The circle nearest the wide side of the ring glows as it passes.
        gen = v[k, 3]
        big = (gen == 0) * np.exp(-(v[k, 0] + u) ** 2 / .9)
        run = (gen > 0) * np.exp(-(((v[k, 0] + u) / 7 - t / (4 * BEAT) * (1 if lvl % 2 == 0 else -1) + .5) % 1 - .5) ** 2 / .012)
        g = np.maximum(big, run)
        X.append(gx); Y.append(gy); Q.append(px); G.append(g)
        Wd.append(np.clip(.5 + px * .016, .5, 2.4) + .8 * g)
        A.append(np.clip(.38 + px / 60, 0, .9) + .3 * g); F.append(.05 * (gen == 0) + .20 * big + .10 * run)
        # Go on inside the inner circle, turned the other way.
        cy = 2 * DEEP / ((2 + DEEP) * 2) - 1        # centre of the image of y = 2
        ox, oy = ox + scale * (-cy * d), oy + scale * (cy * c)
        X.append([ox]); Y.append([oy]); Q.append([IN * scale * R]); G.append([.0]); Wd.append([1.6]); A.append([.8]); F.append([0])
        scale *= IN
        a0 = a0 + np.pi - 4 * np.pi * t / DUR * (1 if lvl % 2 == 0 else -1)
    X.append([0]); Y.append([0]); Q.append([R]); G.append([1.0]); Wd.append([1.8]); A.append([.8]); F.append([0])
    x, y, q, w, g, a, f = (np.concatenate(z).astype(float) for z in (X, Y, Q, Wd, G, A, F))
    o = np.argsort(-q)
    # The very middle: a small gold bead.
    C.dots(img, np.array([C.CX + R * ox]), np.array([C.CY + R * oy]), np.array([scale * R * .55]), C.mix(1), np.ones(1))
    C.rings(img, C.CX + R * x[o], C.CY + R * y[o], q[o], w[o], C.mix(g[o]), np.minimum(1, a[o]), f[o])
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, 4 * BEAT, CHORDS, BEAT)
    for n in range(int(round(DUR / BEAT))):
        ch = CHORDS[n // 4 % 4][1]
        m.add(S.marimba(ch[n % 4]), n * BEAT, .75, 0, .35)
        m.add(S.bell(ch[(n * 3) % 4] + 12), n * BEAT, .28, .2, .6)
        # Sizes of the circles in one gap set the run between two beats: smaller is higher.
        for j, q in enumerate((1, 3, 2, 4, 2, 5, 3)):
            m.add(S.kalimba(ch[q % 4] + 12 * (q // 3)), n * BEAT + (j + 1) * BEAT / 8, .20 if j % 2 else .28, .6 * np.sin(j * 1.9 + n), .5)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
