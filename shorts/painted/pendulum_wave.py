"""Pendulum wave: ten pendulums on one pivot, painted with fading brush trails.

Pendulum i makes 12 + i swings in one cycle, so its string length must follow
L ~ 1 / swings^2. They drift into snakes and zigzags, and after exactly one
cycle they line up again. Each one plucks the centre line as it crosses.
"""
import numpy as np

from shorts.common import synth as S
from shorts.common.hud import GOLD, IVORY, hud
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.painted.brush import daub, fade, finish, night, stroke

NAME = "pendulum_wave"
DUR = 36.0
SWINGS = np.arange(12, 22)
PX, PY, L0, AMP = W / 2, 385.0, 960.0, 296.0
LEN = L0 * (SWINGS[0] / SWINGS) ** 2
SIZE = np.linspace(21, 11, 10)
NOTES = [45, 52, 57, 60, 64, 67, 69, 72, 76, 81]


def pos(i, t):
    x = AMP * np.cos(2 * np.pi * SWINGS[i] * t / DUR)
    return PX + x, PY + np.sqrt(LEN[i] ** 2 - x ** 2)


def events():
    """Centre crossings: quarter and three-quarter points of every swing."""
    return sorted(((k + .5) * DUR / (2 * n), i) for i, n in enumerate(SWINGS) for k in range(2 * n))


def audio(path):
    m = S.Mix(DUR)
    for t, i in events():
        near = sum(abs(t - u) < .05 for u, _ in EV) - 1
        g = .62 / (1 + .12 * near)
        side = .5 if SWINGS[i] * t / DUR % 1 > .5 else -.5
        m.add(S.kalimba(NOTES[i]) if i % 2 else S.marimba(NOTES[i]), t, g * (1.15 if i < 3 else 1), side, .45)
        if i == 0:
            m.add(S.thud(58), t, .3, 0, .2)
    bar = DUR / 12
    for b, c in enumerate([[57, 60, 64], [57, 60, 65], [55, 60, 64], [55, 59, 62]] * 3):
        m.add(S.pad(c, bar), b * bar, .55, 0, .5)
        m.add(S.bass([45, 41, 48, 43][b % 4], 1.6), b * bar, .6, 0, .05)
    m.add(S.bell(69), 0, .8, 0, .7)
    m.add(S.thud(50, 1.6), 0, .7, 0, .4)
    m.write(path)


EV = events()


def video(path, stills=None):
    w = None if stills else Writer(path)
    base, bh = night()
    img, hgt = base.copy(), bh.copy()
    ivory, gold = np.asarray(IVORY, float), np.asarray(GOLD, float)
    s = np.zeros(10)
    for fr in range(-180, int(round(DUR * FPS))):
        t = fr / FPS
        if fr % 3 == 0:
            fade(img, hgt, base, bh, .16)
        for i in range(10):
            pts = np.array([pos(i, t - (4 - j) / 4 / FPS) for j in range(5)])
            s[i] = stroke(img, hgt, pts, SIZE[i] * .30, ivory * .55, s[i], 18, i)
        if fr < 0 or (stills is not None and fr not in stills):
            continue
        a, h = img.copy(), hgt.copy()
        boil = (fr // 5) % 7
        pluck = np.zeros(10)
        for te, i in EV:
            d = (t - te) % DUR
            if d < 1.2:
                pluck[i] = max(pluck[i], np.exp(-d / .24))
        ys = np.linspace(PY, PY + L0 + 34, 90)
        bend = sum(11 * pluck[i] * np.cos(2 * np.pi * 9 * t + i) * np.exp(-((ys - PY - LEN[i]) / 45) ** 2) for i in range(10))
        stroke(a, h, np.stack([PX + bend, ys], 1), 2.6, gold * .75, boil * 31, 16, boil)
        at = [pos(i, t) for i in range(10)]
        for i, (x, y) in enumerate(at):
            stroke(a, h, np.linspace([PX, PY], [x, y], 24), 1.9, ivory * .34, boil * 50 + i, 22, i + boil)
        for i, (x, y) in enumerate(at):
            g = min(1, 1.2 * pluck[i])
            daub(a, h, x, y, SIZE[i] * (1 + .45 * g), ivory * (1 - g) + gold * 1.08 * g, np.arctan2(x - PX, y - PY), 92, 3 * i + boil)
        daub(a, h, PX, PY, 7, gold, .3, 90, boil)
        shot = hud(finish(a, h, fr), "They drift apart,", "then meet again", "NEXT MEETING", f"{DUR - t:.1f} s", t / DUR)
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
