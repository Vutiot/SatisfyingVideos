"""Nine hundred balls thrown almost from the same point: the butterfly effect.

They bounce as one, then their tiny differences grow and they fill the circle.
Halfway the film runs backwards: bounces without loss are the same in both
directions, so the balls find each other again. They start at the wall and
straight away from it, so their return is itself a bounce and the loop closes.
"""
from functools import lru_cache

import numpy as np
from numba import njit

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, N = "butterfly_balls", 28.0, 900
R, G, SUB = 440.0, 1300.0, 16
AIM, WIDE, SPEED = -.40, .05, 620.0    # where they start on the wall, how far apart (radians), how fast
HALF = int(DUR * 30)                      # frames in one direction
SCALE = [57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84]


@njit(cache=True)
def play(x, y, vx, vy, n, sub, g, R):
    m = len(x)
    P, hit = np.zeros((n + 1, m, 2), np.float32), np.full((n + 1, m), -1.0, np.float32)
    dt = 1 / (60 * sub)
    for i in range(m):
        a, b, u, v = x[i], y[i], vx[i], vy[i]
        for f in range(n + 1):
            P[f, i, 0], P[f, i, 1] = a, b
            for s in range(sub):
                a += u * dt
                b += v * dt + g * dt * dt / 2
                v += g * dt
                r2 = a * a + b * b
                if r2 > R * R and a * u + b * v > 0:
                    r = np.sqrt(r2)
                    # Go back to the moment of contact, reflect there, use up the rest of the step.
                    e = (r - R) / ((a * u + b * v) / r)
                    a, b, v = a - u * e, b - v * e + g * e * e / 2, v - g * e
                    r = np.sqrt(a * a + b * b)
                    nx, ny = a / r, b / r
                    d = u * nx + v * ny
                    u, v = u - 2 * d * nx, v - 2 * d * ny
                    a, b, v = a + u * e, b + v * e + g * e * e / 2, v + g * e
                    hit[f, i] = s / sub
    return P, hit


@lru_cache(None)
def film():
    a = AIM + (np.arange(N) / (N - 1) - .5) * WIDE
    c, s = np.cos(a), np.sin(a)
    return play((R - 9) * c, (R - 9) * s, -SPEED * c, -SPEED * s, HALF, SUB, G, R - 9)


def at(t):
    f = t * 60
    f = f if f <= HALF else 2 * HALF - f
    f = np.clip(f, 0, HALF)
    j = min(int(f), HALF - 1)
    P = film()[0]
    return P[j] + (P[j + 1] - P[j]) * (f - j)


@lru_cache(None)
def spread():
    P = film()[0]
    return np.array([np.hypot(*(p - p.mean(0)).T).mean() for p in P])


def frame(t):
    img = C.blank()
    a = np.linspace(0, 2 * np.pi, 361)
    P, hit = film()
    f = t * 60
    rev = f > HALF
    g = np.zeros(361)
    j = int(min(f, 2 * HALF - f))
    for k in range(0, 16):                 # the wall lights up where balls have just touched it
        q = j + k if rev else j - k
        if 0 <= q <= HALF:
            i = np.nonzero(hit[q] >= 0)[0]
            if len(i):
                b = np.arctan2(P[q, i, 1], P[q, i, 0]) % (2 * np.pi)
                c = np.histogram(b, 360, (0, 2 * np.pi))[0].astype(float)
                c = np.convolve(np.r_[c[-6:], c, c[:6]], np.hanning(13), "valid")
                g[:360] = np.maximum(g[:360], np.minimum(1, c / 14) * np.exp(-k / 5))
    r = R + 4 + 5 * g
    x, y = C.CX + r * np.cos(a), C.CY + r * np.sin(a)
    C.lines(img, x[:-1], y[:-1], x[1:], y[1:], 1.5 + 2.4 * g[:-1], C.mix(g[:-1]), .45 + .55 * g[:-1])
    k = np.linspace(0, 1, N)
    tint = np.exp(-((k - .5) / .16) ** 2)
    for s in range(7, 0, -1):              # short trails
        p, o = at(max(0, t - s / 60)) if t >= s / 60 else at(s / 60 - t), at(abs(t - (s - 1) / 60))
        C.lines(img, C.CX + p[:, 0], C.CY + p[:, 1], C.CX + o[:, 0], C.CY + o[:, 1], np.full(N, 2.6 - .28 * s), C.mix(tint), np.full(N, .34 * (1 - s / 8)))
    p = at(t)
    tight = np.exp(-spread()[min(j, HALF)] / 14)
    C.dots(img, C.CX + p[:, 0], C.CY + p[:, 1], np.full(N, 3.6 + 14 * tight), C.mix(tint), np.full(N, .95))
    return img


def labels(t):
    back = t >= DUR / 2
    d = min(t, DUR - t)
    return ("Now play it backwards.", "They all come back", "TIME", f"-{d:.1f} s", t / DUR) if back else \
        ("Nine hundred balls,", "almost the same start", "TIME", f"{d:.1f} s", t / DUR)


def audio(path):
    m = S.Mix(DUR)
    P, hit = film()
    for i, (root, ch) in enumerate([(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 60, 62])] * 2):
        m.add(S.pad(ch, 3.5), i * 3.5, .36, 0, .5)
        m.add(S.bass(root, 2.6), i * 3.5, .40, 0, .05)
    w = 5                                  # landings are heard in windows of 1/12 s
    for a in range(0, HALF, w):
        f, i = np.nonzero(hit[a:a + w] >= 0)
        if not len(i):
            continue
        # Balls that land close together sound as one strong note; scattered ones as a soft shower.
        x, y = P[a + f, i].T
        z = np.exp(1j * np.arctan2(y, x))
        close = abs(z.mean())
        gain = np.sqrt(len(i) / N)
        t = (a + f + hit[a + f, i]).mean() / 60
        for q in range(1 if close > .97 else 2):
            s = i[q * len(i) // 2]
            k = np.nonzero(i == s)[0][0]
            n = SCALE[int(np.clip((R - y[k]) / (2 * R) * 12, 0, 11))]
            for tt in (t + q * .04, DUR - t - q * .04):
                if 0 <= tt < DUR:
                    m.add(S.marimba(n), tt, .25 + 1.0 * gain, float(x[k] / 520), .35)
                    m.add(S.kalimba(n + 12), tt, .10 + .35 * gain, float(x[k] / 520), .5)
                    if gain > .7:
                        m.add(S.thud(62, 1.3), tt, .6, 0, .3)
    m.add(S.bell(69), DUR / 2, .6, 0, .6)
    m.add(S.bell(76), DUR / 2 + .1, .5, 0, .6)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
