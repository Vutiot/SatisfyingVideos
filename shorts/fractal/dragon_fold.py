"""Paper folding: crease every straight piece of a strip at its middle, twelve times over: a dragon.

A new level of creases bends to a right angle every two beats. At the end all the
creases relax together into the straight strip that the first fold starts from.
"""
from functools import lru_cache

import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BEAT, LEVELS = "dragon_fold", 28.0, .875, 12
CHORDS = [(45, [57, 60, 64, 69]), (43, [55, 59, 62, 67]), (41, [57, 60, 65, 69]), (40, [55, 59, 64, 67])]
_i = np.arange(1, 2 ** LEVELS)
_low = _i & -_i
LEV = LEVELS - 1 - np.log2(_low).astype(int)           # 0 is the first fold of the strip
SIGN = np.where((_i // _low) % 4 == 1, 1, -1)
OPEN = 24 * BEAT                                        # then the strip straightens


def creases(t):
    """Turn at each crease level: 0 straight, 90 dragon."""
    k = np.arange(LEVELS)
    a = 90 * C.ease((t - 2 * k * BEAT) / (2.7 * BEAT))
    end = np.clip((t - OPEN) / (DUR - OPEN), 0, 1)
    return a * (1 - C.ease(end)) if end > 0 else a


def shape(t):
    a = np.radians(creases(t))
    head = np.r_[0, np.cumsum(SIGN * a[LEV])]
    p = np.r_[0, np.cumsum(np.exp(1j * head))]
    return p


@lru_cache(None)
def view():
    """Centre and size of the figure at each frame, smoothed."""
    n = int(DUR * 60)
    c, s = np.zeros(n, complex), np.zeros(n)
    for f in range(n):
        p = shape(f / 60)
        c[f] = (p.real.min() + p.real.max()) / 2 + 1j * (p.imag.min() + p.imag.max()) / 2
        s[f] = np.abs(p - c[f]).max()
    return c, s


def labels(t):
    n = int(np.clip(np.floor(t / (2 * BEAT) + .15) + 1, 1, 12))
    return "Fold a line in half,", "again and again", "FOLDS", str(n), t / DUR


def frame(t):
    img = C.blank()
    c, s = view()
    f = int(round(t * 60)) % len(s)
    p = (shape(t) - c[f]) / s[f] * 446
    # Turn steadily; at the loop point the straight strip has the same heading again.
    z = p * np.exp(1j * (2 * np.pi * t / DUR))
    x, y = C.CX + z.real, C.CY + z.imag
    u = np.arange(len(x) - 1) / (len(x) - 1)
    w = (u - t / (4 * BEAT)) % 1.0
    # Gold runs along the strip from end to end.
    g = np.exp(-np.minimum(w, 1 - w) ** 2 / .0022)
    bent = creases(t).sum() / 90               # a bold line that gets finer as the folds add up
    wd = np.full(len(u), 1.1 + 3.6 * np.exp(-bent / 4.5))
    # Round the corners of the curve so that touching folds stay readable.
    fold = creases(t)[LEV]
    q = np.r_[0, .30 * np.clip(1 - np.abs(fold - 90) / 90, 0, 1) ** .5, 0]      # no rounding while straight
    qa, qb = q[:-1], q[1:]
    ax, ay, bx, by = x[:-1] + (x[1:] - x[:-1]) * qa, y[:-1] + (y[1:] - y[:-1]) * qa, x[1:] - (x[1:] - x[:-1]) * qb, y[1:] - (y[1:] - y[:-1]) * qb
    C.lines(img, ax, ay, bx, by, wd + .9 * g, C.mix(g), .60 + .40 * g)
    C.lines(img, bx[:-1], by[:-1], ax[1:], ay[1:], wd[1:] + .9 * g[1:], C.mix(g[1:]), .60 + .40 * g[1:])
    e = np.array([0, -1])
    C.dots(img, x[e], y[e], np.full(2, 9.0), C.mix(np.ones(2)), np.ones(2))
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, 4 * BEAT, CHORDS, BEAT)
    for n in range(32 * 4):
        t = n * BEAT / 4
        ch = CHORDS[n // 16 % 4][1]
        # The creases themselves are the tune: left folds step up, right folds step down.
        lvl = int(3 + SIGN[: n % 16].sum() * .8 + (n // 16) // 2) % 8
        m.add(S.pluck(ch[lvl % 4] + 12 * (lvl // 4), .45), t, .50 if n % 4 == 0 else .30, .5 * SIGN[n], .45)
    for k in range(12):
        ch = CHORDS[k // 2 % 4][1]
        m.add(S.marimba(ch[k % 4]), 2 * k * BEAT + BEAT, .8, 0, .4)
        m.add(S.thud(60, 1.3), 2 * k * BEAT + BEAT, .5, 0, .3)
        m.add(S.shaker(.12), 2 * k * BEAT + BEAT, .4, 0, .3)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
