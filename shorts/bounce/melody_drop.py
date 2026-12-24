"""One ball falls through a run of small bars and plays a tune on them.

The tune comes first. Between two notes the ball is in free fall, so each
note's length fixes where the next bar has to be; the bar is tilted along the
exact mirror direction of the bounce.
"""
from functools import lru_cache

import numpy as np
from numba import njit

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, BAR = "melody_drop", 28.0, 3.5
E8 = BAR / 8
G, FALL, BALL, HALF = 5200.0, 215.0, 19.0, 58.0
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]
# (length in eighths, note) for each bar; two phrases of four bars.
TUNE = [[(2, 69), (1, 72), (1, 76), (2, 74), (1, 72), (1, 69)], [(2, 72), (1, 76), (1, 69), (2, 65), (2, 69)],
        [(1, 67), (1, 72), (2, 76), (1, 79), (1, 76), (2, 72)], [(2, 74), (1, 79), (1, 71), (2, 67), (1, 71), (1, 74)],
        [(1, 76), (1, 74), (1, 72), (1, 69), (2, 72), (2, 76)], [(2, 77), (1, 76), (1, 72), (2, 69), (1, 65), (1, 72)],
        [(1, 79), (1, 76), (1, 72), (1, 76), (2, 79), (2, 76)], [(2, 74), (1, 71), (1, 67), (1, 71), (1, 74), (2, 71)]]


@njit(cache=True)
def space(X, Y, L, vx, vy, nx, ny, period):
    """Smallest distance from the flight to any bar that is not being played, and a penalty for all tight spots."""
    n, room, cost = len(L), 1e9, 0.0
    for i in range(n):
        for j in range(i - 9, i + 10):
            k = j % n
            bx, by = X[k] - nx[k] * BALL, Y[k] + (j // n) * period - ny[k] * BALL
            near = 1e9
            for q in range(8 if j == i else 0, 33 if j == i + 1 else 41):
                u = L[i] * q / 40
                px, py = X[i] + vx[i] * u, Y[i] + vy[i] * u + G * u * u / 2
                s = min(HALF, max(-HALF, -(px - bx) * ny[k] + (py - by) * nx[k]))
                near = min(near, np.sqrt((px - bx + ny[k] * s) ** 2 + (py - by - nx[k] * s) ** 2))
            room = min(room, near)
            cost += max(0.0, BALL + 14 - near) ** 2
    return room, cost


def flight(x, y, L):
    X, Y = np.r_[x, x[0]], np.r_[y, DUR * FALL]
    vx, vy = np.diff(X) / L, np.diff(Y) / L - G * L / 2
    nx, ny = vx - np.roll(vx, 1), vy - np.roll(vy + G * L, 1)      # leaving minus arriving
    k = np.hypot(nx, ny)
    return vx, vy, nx / k, ny / k


@lru_cache(None)
def run():
    """Bounce times, notes, places, speeds and bar directions; the last hop leads back below the first bar."""
    L = np.array([n[0] for b in TUNE for n in b]) * E8
    note = [n[1] for b in TUNE for n in b]
    T = np.r_[0, np.cumsum(L)[:-1]]
    n = len(L)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-340, 340, n), T * FALL
    x[0] = 0
    low = 1e18
    for k in range(60000):                 # move one bar at a time until the ball has room everywhere
        a, b = x.copy(), y.copy()
        if k:
            i = rng.integers(1, n)
            a[i], b[i] = rng.uniform(-340, 340), T[i] * FALL + rng.uniform(-26, 26)
        hop = np.abs(np.diff(np.r_[a, a[0]]))
        room, c = space(np.r_[a, a[0]], np.r_[b, DUR * FALL], L, *flight(a, b, L), DUR * FALL)
        c += (np.maximum(0, 90 - hop) ** 2).sum() + (np.maximum(0, hop / L - 900) ** 2).sum()
        # Accept slightly worse layouts now and then at first, so the search does not get stuck.
        if c <= low + 300 * max(0, 1 - k / 30000) * rng.random():
            low, x, y = c, a, b
        if c == 0:
            break
    room, _ = space(np.r_[x, x[0]], np.r_[y, DUR * FALL], L, *flight(x, y, L), DUR * FALL)
    return (room, T, L, note, x, y, *flight(x, y, L))


def ball(t):
    _, T, L, note, x, y, vx, vy, *_ = run()
    lap, u = divmod(t, DUR)
    i = np.searchsorted(T, u + 1e-9, side="right") - 1
    d = u - T[i]
    return x[i] + vx[i] * d, y[i] + vy[i] * d + G * d * d / 2 + lap * DUR * FALL, i, d, vx[i], vy[i] + G * d


def labels(t):
    return "The bounces", "write the melody", "NOTES PLAYED", str(int((run()[1] <= t + 1e-9).sum())), t / DUR


def frame(t):
    img = C.blank()
    _, T, L, note, x, y, vx, vy, nx, ny = run()
    cam = t * FALL
    n = len(T)
    A = [[] for _ in range(7)]
    for lap in (-1, 0, 1):
        age = t - (T + lap * DUR)
        by = C.CY + 120 + y + lap * DUR * FALL - cam
        k = np.nonzero((by > 250) & (by < 1480))[0]
        for i in k:
            a = age[i]
            hit = np.exp(-a / .35) if a >= 0 else 0
            # The bar gives way under the ball and springs back.
            dip = 13 * np.exp(-a / .10) * np.cos(a * 34) if a >= 0 else 0
            cx, cy = C.CX + x[i] - nx[i] * (BALL + 5 + dip), by[i] - ny[i] * (BALL + 5 + dip)
            w = HALF * (1 + .22 * hit)
            seen = min(1, (1400 - by[i]) / 120, (by[i] - 320) / 160)
            for z, v in zip(A, (cx - ny[i] * w, cy + nx[i] * w, cx + ny[i] * w, cy - nx[i] * w, 3.4 + 2.2 * hit, max(hit, .30 * (a >= 0)), max(0, seen) * (.62 + .38 * hit if a >= 0 else .50))):
                z.append(v)
            if 0 <= a < .7:                # a thin wave leaves the point of contact
                C.rings(img, *(np.array([v], float) for v in (C.CX + x[i], by[i], 24 + 190 * a ** .6, 1.3)), C.mix(1), np.array([.75 * (1 - a / .7) ** 2]), np.zeros(1))
    A = [np.array(v, float) for v in A]
    C.lines(img, *A[:5], C.mix(A[5]), A[6])
    # Trail: where the ball was during the last 0.45 s.
    s = np.linspace(0, .45, 46)
    p = np.array([ball(t - q + DUR)[:2] for q in s])
    px, py = C.CX + p[:, 0], C.CY + 120 + p[:, 1] - DUR * FALL - cam
    f = 1 - s / .45
    C.lines(img, px[1:], py[1:], px[:-1], py[:-1], 1 + 9 * f[:-1] ** 1.6, C.mix(np.ones(45)), .55 * f[:-1] ** 1.5)
    C.dots(img, px[:1], py[:1], np.array([BALL]), C.mix(0), np.ones(1))
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4, soft=.22, pad=.5, bass=.45)
    _, T, L, note, x, *_ = run()
    for t, l, n, q in zip(T, L, note, x):
        m.add(S.marimba(n), t, .95, q / 420, .35)
        m.add(S.kalimba(n + 12), t, .30, q / 420, .5)
        m.add(S.wood(820), t, .12, q / 420, .3)
    for i in range(int(round(DUR / E8))):
        ch = CHORDS[i // 8 % 4][1]
        if i % 2:
            m.add(S.pluck(ch[(i // 2) % 4], .35), i * E8, .16, .4 * (-1) ** (i // 2), .5)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
