"""A ball bounces inside turning rings. Each ring has one opening; when the ball finds it, the ring bursts."""
from functools import lru_cache

import numpy as np
from numba import njit

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, RINGS = "ring_escape", 30.0, 9
R0, DR, BALL = 118.0, 40.0, 14.0
RAD = R0 + DR * np.arange(RINGS)
GAP = np.arcsin(np.minimum(.8, (44 + 2.5 * np.arange(RINGS)) / RAD))         # half opening
SPIN = np.array([1.05 * (-1) ** i * (1 - .055 * i) for i in range(RINGS)])
SUB = 12
SCALE = [57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93]


@njit(cache=True)
def play(phase, rad, gap, spin, vx, vy, n, sub, ball):
    """Positions per frame, bounces (time, x, y, ring) and the moment each ring is left."""
    P, hits, nh, out, cur = np.zeros((n, 2)), np.zeros((900, 4)), 0, np.full(len(rad), 1e9), 0
    x = y = 0.0
    dt = 1 / (60 * sub)
    for f in range(n):
        P[f, 0], P[f, 1] = x, y
        for s in range(sub):
            t = f / 60 + s * dt
            vy += 1100 * dt
            x += vx * dt
            y += vy * dt
            r = np.sqrt(x * x + y * y)
            if cur < len(rad) and r > rad[cur] - ball and vx * x + vy * y > 0:
                a = np.arctan2(y, x) - phase[cur] - spin[cur] * t
                a = abs((a + np.pi) % (2 * np.pi) - np.pi)
                if a < gap[cur] - .5 * ball / rad[cur]:
                    out[cur] = t
                    cur += 1
                else:
                    nx, ny = x / r, y / r
                    d = vx * nx + vy * ny
                    vx, vy = vx - 2 * d * nx, vy - 2 * d * ny
                    v = np.sqrt(vx * vx + vy * vy)      # lively, but never too fast to follow
                    w = min(1420.0, max(1050.0, v))
                    vx, vy = vx * w / v, vy * w / v
                    x, y = nx * (rad[cur] - ball), ny * (rad[cur] - ball)
                    if nh < 900:
                        hits[nh] = np.array([t, x + nx * ball, y + ny * ball, cur])
                        nh += 1
    return P, hits[:nh], out


@lru_cache(None)
def game():
    """Among many starts, the one whose escapes are the most evenly spread over the video."""
    best = None
    want = np.linspace(2.2, DUR - 3.6, RINGS)
    for seed in range(20000):
        r = np.random.default_rng(seed)
        ph, a = r.random(RINGS) * 2 * np.pi, r.random() * 2 * np.pi
        P, h, out = play(ph, RAD, GAP, SPIN, 1000 * np.cos(a), 1000 * np.sin(a), int(DUR * 60), SUB, BALL)
        if out[-1] > DUR - 1.5:
            continue
        e = np.abs(out - want).max()
        if best is None or e < best[0]:
            best = e, ph, P, h, out
    return best


def labels(t):
    n = int((game()[4] > t).sum())
    return "Find the way out,", "nine times", "RINGS LEFT", str(n if t < DUR - 1.6 else RINGS), t / DUR


def arc(img, r, a0, half, wd, k, al):
    """Ring with an opening of +-half around a0; k and al may vary along the ring."""
    n = max(40, int(r * .55))
    a = a0 + np.linspace(half, 2 * np.pi - half, n + 1)
    x, y = C.CX + r * np.cos(a), C.CY + r * np.sin(a)
    C.lines(img, x[:-1], y[:-1], x[1:], y[1:], np.full(n, wd), C.mix(np.full(n, k) if np.isscalar(k) else k(a[:-1])), np.full(n, al))


def frame(t):
    img = C.blank()
    _, ph, P, h, out = game()
    back = DUR - 1.7                       # the rings come back and a new ball waits in the middle
    for i in range(RINGS):
        a0 = ph[i] + SPIN[i] * t
        if t < out[i]:
            rec = h[(h[:, 3] == i) & (h[:, 0] <= t) & (h[:, 0] > t - 1)]
            glow = [(q[0], np.arctan2(q[2], q[1])) for q in rec]
            now = i == (out <= t).sum()

            def k(a, glow=glow):
                z = np.zeros(len(a))
                for t0, b in glow:
                    d = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) * RAD[i]
                    z = np.maximum(z, np.exp(-(t - t0) / .28) * np.exp(-((d - 420 * (t - t0)) / 60) ** 2))
                return z
            kick = sum(5 * np.exp(-(t - t0) / .07) for t0, _ in glow)
            arc(img, RAD[i] + kick, a0, GAP[i], 2.9 if now else 2.0, k, .92 if now else .50)
        elif t - out[i] < 1.0:             # the ring breaks into dust
            u = t - out[i]
            g = np.random.default_rng(i)
            n = int(RAD[i] * .9)
            a = a0 - SPIN[i] * u + GAP[i] + g.random(n) * (2 * np.pi - 2 * GAP[i])
            v = 60 + 330 * g.random(n)
            x = C.CX + RAD[i] * np.cos(a) + np.cos(a) * v * u - np.sin(a) * SPIN[i] * RAD[i] * u
            y = C.CY + RAD[i] * np.sin(a) + np.sin(a) * v * u + np.cos(a) * SPIN[i] * RAD[i] * u + 420 * u * u
            C.dots(img, x, y, 1.4 + 1.6 * g.random(n), C.mix(np.exp(-u / .35) * np.ones(n)), np.full(n, (1 - u) ** 1.3))
        if t > back:
            u = C.ease((t - back - .09 * i) / .85)
            if u > 0:                      # same place and turn as at the start of the loop
                tt = t - DUR
                arc(img, RAD[i] * (.25 + .75 * u), ph[i] + SPIN[i] * tt - 2.2 * (1 - u) * np.sign(SPIN[i]), GAP[i], 2.0 + .9 * (i == 0) * u, 1 - float(u), float(u) * (.92 if i == 0 else .50))
    f = t * 60
    q = np.maximum(0, f - np.arange(26) * .8)
    j = np.minimum(q.astype(int), len(P) - 2)
    p = P[j] + (P[j + 1] - P[j]) * (q - j)[:, None]
    s = 1 - np.arange(26) / 26
    if np.hypot(*p[0]) < 1400:
        C.lines(img, C.CX + p[1:, 0], C.CY + p[1:, 1], C.CX + p[:-1, 0], C.CY + p[:-1, 1], 1 + (BALL - 4) * s[:-1] ** 1.5, C.mix(np.ones(25)), .55 * s[:-1] ** 1.5)
        C.dots(img, C.CX + p[:1, 0], C.CY + p[:1, 1], np.array([BALL]), C.mix(0), np.ones(1))
    if t > DUR - .9:
        C.dots(img, np.array([C.CX]), np.array([C.CY]), np.array([BALL * C.ease((t - DUR + .9) / .7)]), C.mix(0), np.ones(1))
    return img


def audio(path):
    m = S.Mix(DUR)
    _, ph, P, h, out = game()
    for i, (root, ch) in enumerate([(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 60, 62])] * 2):
        m.add(S.pad(ch, 3.75), i * 3.75, .38, 0, .5)
        m.add(S.bass(root, 2.8), i * 3.75, .40, 0, .05)
    last = -1
    c = 0
    for t, x, y, r in h:
        if t - last < .035:
            continue
        c = c + 1 if t - last < 2 else 0
        last = t
        # Each bounce is one step of a scale; the scale starts higher in every ring.
        n = SCALE[int(min(15, r + abs((c % 12) - 6)))]
        m.add(S.kalimba(n), t, .55, x / 520, .4)
        m.add(S.marimba(n), t, .45, x / 520, .3)
    for i, t in enumerate(out):
        m.add(S.thud(52, 1.5), t, .75, 0, .35)
        m.add(S.hiss(.7, 1500, 9000) * np.exp(-np.arange(int(.7 * S.SR)) / S.SR / .14), t, .55, 0, .4)
        for j in range(3):
            m.add(S.bell(SCALE[min(15, i + 2 * j)] + 12), t + .07 * j, .30, .4 * (j - 1), .6)
    for i in range(RINGS):
        m.add(S.kalimba(SCALE[i] + 12), DUR - 1.7 + .09 * i + .3, .28, (i - 4) / 6, .5)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
