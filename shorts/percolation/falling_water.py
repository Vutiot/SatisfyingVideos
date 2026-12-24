"""Directed percolation: water trickles down through a slanted net with doors closed at random.

Just above the critical share of open bonds (0.6447) the streams split, die and
meet again for ever. The net repeats, so the fall never ends.
"""
from functools import lru_cache

import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BAR = "falling_water", 28.0, 3.5
COLS, DX, DY = 44, 21.5, 19.0
RATE = 48 / BAR                           # rows per second
ROWS = int(round(RATE * DUR))             # rows in the repeating net
CHORDS = [(45, [57, 60, 64, 69]), (43, [55, 59, 62, 67]), (41, [57, 60, 65, 69]), (43, [55, 59, 62, 67])]
FRONT = 1270.0


@lru_cache(None)
def net():
    """wet[row, col]; go[row, col, side]: bonds down-left and down-right that carry water."""
    # The share of open bonds dips and swells every two bars: a few threads, then a delta.
    p = .672 + .055 * np.cos(2 * np.pi * np.arange(ROWS) / ROWS * 4)
    for seed in range(200):
        open_ = np.random.default_rng(seed).random((ROWS, COLS, 2)) < p[:, None, None]
        row = np.ones(COLS, bool)
        for lap in range(4):
            wet, go, first = np.zeros((ROWS, COLS), bool), np.zeros((ROWS, COLS, 2), bool), row
            for r in range(ROWS):
                wet[r] = row
                go[r] = open_[r] & row[:, None]
                # Even rows sit half a step left of odd rows.
                L, Rr = (go[r, :, 0], go[r, :, 1])
                nxt = np.zeros(COLS, bool)
                if r % 2 == 0:
                    nxt |= Rr
                    nxt[:-1] |= L[1:]
                else:
                    nxt |= L
                    nxt[1:] |= Rr[:-1]
                row = nxt
        if (row == first).all() and wet.sum(1).min() >= 4:
            break
    else:
        raise RuntimeError("the stream dried up")
    # Flow: how much of the water below comes through here.
    q = np.ones((ROWS, COLS))
    for r in range(3 * ROWS - 1, -1, -1):
        r %= ROWS
        n = q[(r + 1) % ROWS]
        a, b = (np.r_[0, n[:-1]], n) if r % 2 == 0 else (n, np.r_[n[1:], 0])
        q[r] = np.minimum(40, .05 + .93 * (go[r, :, 0] * a + go[r, :, 1] * b))
    return wet, go, q


def labels(t):
    r = int(t * RATE) % ROWS
    return "It splits, it fades,", "it never stops", "STREAMS", str(int(net()[0][r].sum())), t / DUR


def xy(r, c):
    return C.CX + (c - (COLS - 1) / 2 + .25 - .5 * (r % 2 == 0)) * DX


def frame(t):
    img = C.blank()
    wet, go, q = net()
    s = t * RATE
    head = int(s)
    X0, Y0, X1, Y1, Wd, Al, Gd = [], [], [], [], [], [], []
    for r in range(head - int((FRONT - 330) / DY) - 1, head + 1):
        k = r % ROWS
        y0 = FRONT + (r - s) * DY
        part = min(1, s - r)
        old = (s - r) * DY / (FRONT - 340)
        fade = np.clip((1 - old) / .30, 0, 1)
        for side, dx in ((0, -.5), (1, .5)):
            c = np.nonzero(go[k, :, side])[0]
            if not len(c):
                continue
            x0 = xy(r, c)
            f = np.clip(np.log(q[k, c] + .3) / np.log(12) + .35, .06, 1)
            # Bright drops run down the threads faster than the net rises.
            drop = np.exp(-(((r - 2.0 * s + 5 * np.sin(c * .9)) / 21) % 1 - .5) ** 2 / .008) * f
            young = np.exp(-(s - r) / 3.0)
            X0.append(x0); Y0.append(np.full(len(c), y0)); X1.append(x0 + dx * DX * part); Y1.append(np.full(len(c), y0 + DY * part))
            Wd.append(.7 + 2.3 * f + 1.6 * drop + 1.0 * young); Gd.append(np.maximum(young, drop)); Al.append((.26 + .5 * f + .5 * np.maximum(young, drop)).clip(0, 1) * fade)
    a = [np.concatenate(v) for v in (X0, Y0, X1, Y1, Wd, Gd, Al)]
    C.lines(img, *a[:5], C.mix(a[5]), a[6])
    tip = np.nonzero(wet[head % ROWS])[0]
    C.dots(img, xy(head, tip), np.full(len(tip), FRONT + (head - s) * DY), np.full(len(tip), 4.0), C.mix(np.ones(len(tip))), np.ones(len(tip)))
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4)
    wet, go, _ = net()
    step = BAR / 16
    for n in range(int(round(DUR / step))):
        r = 3 * n % ROWS
        ch = CHORDS[int(n * step / BAR + 1e-9) % 4][1]
        c = np.nonzero(wet[r])[0]
        # The streams are read like a music box: two of them pluck a tooth on every step.
        for j in (n * 7 % len(c), (n * 7 + len(c) // 2) % len(c))[: 2 if n % 2 == 0 else 1]:
            lvl = int(c[j] / COLS * 8)
            m.add(S.kalimba(ch[lvl % 4] + 12 * (lvl // 4)), n * step, .24 + .010 * len(c), (c[j] / COLS - .5) * 1.4, .5)
    h = S.hiss(BAR * 1.1, 900, 5000)
    for i in range(int(round(DUR / BAR))):      # soft water
        m.add(h * np.sin(np.linspace(0, np.pi, len(h))) ** 1, i * BAR, .28, 0, .3)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
