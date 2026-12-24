"""Times-table heart: join point n to point k*n on a circle of 64 points.

k = 2 makes a heart-shaped cardioid, 3 gives two lobes, 4 three, and so on.
Every thread is a string: the longer it is, the lower it sounds. At the end k
glides back to 1, where every thread joins a point to itself and vanishes, so
the loop restarts from an empty circle.
"""
import colorsys

import numpy as np

from shorts.common import synth as S
from shorts.common.caption import caption
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.painted.brush import daub, finish, stroke, wash

NAME = "times_table_heart"
N, BAR = 64, 2.0
CX, CY, R = W / 2, 830, 478
CAPTION = "Join every n to 2n"
# (start bar, bars, kind, k from, k to)
PLAN = [(0, 4, "build", 2, 2), (4, 1, "morph", 2, 3), (5, 1, "strum", 3, 3), (6, 1, "morph", 3, 4),
        (7, 1, "strum", 4, 4), (8, 1, "morph", 4, 5), (9, 1, "strum", 5, 5), (10, 1, "morph", 5, 7),
        (11, 1, "strum", 7, 7), (12, 2, "home", 7, 1)]
DUR = 14 * BAR
CHORDS = [[45, 52, 57, 60, 64], [41, 48, 53, 57, 60], [48, 52, 55, 60, 64], [43, 50, 55, 59, 62]]  # Am F C G
SCALE = [57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88]


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def state(t):
    b = t / BAR
    for s, n, kind, k0, k1 in PLAN:
        if s <= b < s + n:
            x = (b - s) / n
            return kind, x, k0 + (k1 - k0) * ease(x)
    raise ValueError(t)


def length(n, k):
    return abs(np.sin(np.pi * n * (k - 1) / N))


def note(n, k, scale=SCALE):
    return scale[int(round((1 - length(n, k)) * (len(scale) - 1)))]


def events():
    """(time, thread, k, loudness) for each plucked thread."""
    ev = [(i * 4 * BAR / N, i, 2, 1.0) for i in range(N)]
    for s, n, kind, _k, k in PLAN:
        if kind == "strum":
            ev += [((s + i / N) * BAR, i, k, .5 if i % 4 else .95) for i in range(N)]
    return ev


def audio(path):
    m = S.Mix(DUR)
    for t, n, k, v in events():
        if length(n, k) < 1e-6:
            m.add(S.wood(1200), t, .5, 0, .2)
            continue
        c = CHORDS[int(t / BAR) % 4]
        sc = SCALE if k == 2 else sorted({x + 12 * o for x in c[1:] for o in (0, 1, 2)})
        m.add(S.pluck(note(n, k, sc), .58), t, .55 * v, .7 * np.sin(2 * np.pi * n / N), .4)
    for b in range(14):
        c = CHORDS[b % 4]
        m.add(S.pad([x + 12 for x in c[1:4]], BAR), b * BAR, .42, 0, .5)
        for q in range(4):
            tt = (b + q / 4) * BAR
            if b >= 2:
                m.add(S.kick() if q % 2 == 0 else S.snap(), tt, .7 if q % 2 == 0 else .5, 0, .08)
            m.add(S.bass(c[0] if q != 3 else c[1], .45), tt, .7 if b else .4, 0, .03)
            m.add(S.shaker(), tt + BAR / 8, .5, .3, .1)
    for s, n, kind, k0, k1 in PLAN:
        if kind in ("morph", "home"):
            # The sliding threads are heard as a sweep that lands on the next bar.
            d = n * BAR
            t = np.arange(int(d * S.SR)) / S.SR
            up = ease(t / d)
            f = 220 * 2 ** (up if kind == "morph" else 1.5 * (1 - up))
            x = sum(np.sin(2 * np.pi * np.cumsum(f * r) / S.SR) / r for r in (1, 1.5, 2)) * np.sin(np.pi * t / d) ** 1.5
            m.add(S._fade(x, .02, .05), s * BAR, .16, 0, .5)
            m.add(S.hiss(d, 900, 6000) * np.linspace(0, 1, int(d * S.SR)) ** 2, s * BAR, .7, 0, .3)
            m.add(S.thud(55), (s + n) * BAR, .8, 0, .15)
    m.write(path)


def ink(n):
    r, g, b = colorsys.hsv_to_rgb((n / N * .85 + .93) % 1, .72, 1.0)
    return 255 * r, 255 * g, 255 * b


def turn(t):
    """The whole figure turns 72 degrees in each glide: one full turn per loop."""
    return 2 * np.pi / 5 * sum(ease((t / BAR - s) / n) for s, n, kind, *_ in PLAN if kind in ("morph", "home"))


def point(n, rot):
    a = 2 * np.pi * n / N - np.pi / 2 + rot
    return np.array([CX + R * np.cos(a), CY + R * np.sin(a)])


def video(path, stills=None):
    w = None if stills else Writer(path)
    paper = wash((27, 24, 46), seed=3)
    ev = events()
    inks = [ink(n) for n in range(N)]
    q = np.linspace(0, 1, 15)
    for fr in range(int(round(DUR * FPS))):
        if stills is not None and fr not in stills:
            continue
        t = fr / FPS
        kind, x, k = state(t)
        img, hgt = paper[0].copy(), paper[1].copy()
        boil = (fr // 5) % 7
        hit = np.zeros(N)
        ago = np.full(N, 99.0)
        for te, n, _k, v in ev:
            if 0 <= t - te < 2.5:
                ago[n] = min(ago[n], t - te)
                hit[n] = max(hit[n], v * np.exp(-(t - te) / .3))
        shown = min(N, int(t / (4 * BAR / N) + 1e-6) + 1) if kind == "build" else N
        swing = np.sin(np.pi * x) if kind in ("morph", "home") else 0
        rot = turn(t)
        for n in range(shown):
            a, b = point(n, rot), point(n * k, rot)
            d = b - a
            L = np.hypot(*d)
            if L < 3:
                continue
            grow = min(1, ago[n] / .10) if kind == "build" else 1
            nrm = np.array([-d[1], d[0]]) / L
            wob = 15 * hit[n] * np.cos(2 * np.pi * 11 * ago[n]) * np.sin(np.pi * q) + 26 * swing * np.sin(np.pi * q) * np.sin(n * .7 + 9 * x)
            pts = a + d * (q * grow)[:, None] + nrm * wob[:, None]
            c = np.asarray(inks[n]) * (.80 + .2 * hit[n]) + 70 * hit[n]
            stroke(img, hgt, pts, 5.2 + 4.5 * hit[n], c, n * 71 + boil * 13, 26, n + boil)
        for n in range(N):
            p = point(n, rot)
            daub(img, hgt, *p, 11 + 12 * hit[n], inks[n] if n < shown else (120, 112, 140), n, 90, (n + boil) % 9)
        if kind in ("build", "strum"):
            n = x * N
            lead = point(n, rot)
            daub(img, hgt, *lead, 27, (255, 248, 230), 2 * n, 90, boil)
        beat = np.exp(-(t % (BAR / 2)) / .08)
        shot = finish(img, hgt, fr, 1 + .04 * beat)
        shot = caption(shot, f"\u00d7 {k:.0f}" if abs(k - round(k)) < .02 else f"\u00d7 {k:.1f}", 9, (255, 190, 84), 0, 99, y=1440)
        shot = caption(shot, CAPTION, t, (255, 246, 226))
        if stills is not None:
            yield fr, shot
        else:
            w.write(shot)
    if w:
        w.close()


def main():
    d = out_dir(NAME)
    audio(d / "sound.wav")
    list(video(d / "picture.mp4"))
    mux(d / "picture.mp4", d / "sound.wav", d / f"{NAME}.mp4")


if __name__ == "__main__":
    main()
