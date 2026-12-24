"""Pendulum wave: ten pendulums on one pivot, painted with fading brush trails.

Pendulum i makes 12 + i swings in one cycle, so its string length must follow
L ~ 1 / swings^2. They drift into snakes and zigzags, and after exactly one
cycle they line up again. Each one plucks the centre line as it crosses.
"""
import numpy as np
from numba import njit

from shorts.common import synth as S
from shorts.common.caption import caption
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.painted.brush import daub, finish, splatter, stroke, wash

NAME = "pendulum_wave"
DUR = 36.0
SWINGS = np.arange(12, 22)
PX, PY, L0, AMP = W / 2, 150.0, 1330.0, 415.0
LEN = L0 * (SWINGS[0] / SWINGS) ** 2
GAPS = -np.diff(LEN, append=LEN[-1] - 40)
SIZE = np.clip(GAPS * .47, 19, 92)
NOTES = [45, 52, 57, 60, 64, 67, 69, 72, 76, 81]
INKS = [(255, 77, 77), (255, 128, 54), (255, 183, 44), (214, 219, 74), (96, 206, 122),
        (52, 200, 190), (66, 160, 240), (124, 116, 240), (196, 104, 226), (255, 112, 176)]
CAPTION = "Each one swings 1 more time"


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
            m.add(S.thud(58), t, .55, 0, .1)
    bar = DUR / 12
    for b, c in enumerate([[57, 60, 64], [57, 60, 65], [55, 60, 64], [55, 59, 62]] * 3):
        m.add(S.pad(c, bar), b * bar, .55, 0, .5)
        m.add(S.bass([45, 41, 48, 43][b % 4], 1.6), b * bar, .6, 0, .05)
    for i in range(48):
        m.add(S.shaker(), i * DUR / 48, .35, .4, .2)
    m.add(S.bell(69), 0, .8, 0, .7)
    m.add(S.kick(), 0, 1.0, 0, .2)
    m.write(path)


EV = events()


@njit(cache=True)
def fade(img, hgt, base, bh, k):
    """Pull the trails back toward the bare paper."""
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            for c in range(3):
                d = np.int64(base[y, x, c]) - np.int64(img[y, x, c])
                if d:
                    s = int(d * k)
                    img[y, x, c] += np.uint8((s if s else (1 if d > 0 else -1)) & 255)
            d = np.int64(bh[y, x]) - np.int64(hgt[y, x])
            hgt[y, x] = np.uint8(np.int64(hgt[y, x]) + int(d * k))


def video(path, stills=None):
    w = None if stills else Writer(path)
    base, bh = wash((22, 38, 62), seed=5)
    img, hgt = base.copy(), bh.copy()
    rng = np.random.default_rng(4)
    s = np.zeros(10)
    lead_in = 180
    for fr in range(-lead_in, int(round(DUR * FPS))):
        t = fr / FPS
        if fr % 3 == 0:
            fade(img, hgt, base, bh, .23)
        for i in range(10):
            pts = np.array([pos(i, t - (4 - j) / 4 / FPS) for j in range(5)])
            v = np.hypot(*(pts[-1] - pts[0]))
            s[i] = stroke(img, hgt, pts, SIZE[i] * (.42 + .02 * v), INKS[i], s[i], 22, i)
        for te, i in EV:
            if te <= t % DUR < te + 1 / FPS - 1e-6:
                splatter(img, hgt, PX, PY + LEN[i], 60, 9, INKS[i], rng, 9)
        if fr < 0 or (stills is not None and fr not in stills):
            continue
        a, h = img.copy(), hgt.copy()
        boil = (fr // 5) % 7
        pluck = np.zeros(10)
        for te, i in EV:
            d = (t - te) % DUR
            if d < 1.2:
                pluck[i] = max(pluck[i], np.exp(-d / .22)) if d else 1
        # The centre line, which bends where it is plucked.
        ys = np.linspace(PY, PY + L0 + 60, 90)
        bend = sum(20 * pluck[i] * np.cos(2 * np.pi * 9 * t + i) * np.exp(-((ys - PY - LEN[i]) / 60) ** 2) for i in range(10))
        stroke(a, h, np.stack([PX + bend, ys], 1), 5, (250, 238, 214), boil * 31, 25, boil)
        for i in range(10):
            x, y = pos(i, t)
            stroke(a, h, np.linspace([PX, PY], [x, y], 24), 2.6, np.asarray(INKS[i]) * .75 + 40, boil * 50 + i, 15, i + boil)
        for i in range(10):
            x, y = pos(i, t)
            ang = np.arctan2(x - PX, y - PY)
            r = SIZE[i] * (1 + .22 * pluck[i])
            daub(a, h, x, y, r * 1.12, (250, 238, 214), ang, 80, i + boil)
            daub(a, h, x, y, r * .96, np.asarray(INKS[i]) + 50 * pluck[i], ang + .5, 95, 3 * i + boil)
        daub(a, h, PX, PY, 26, (250, 238, 214), .3, 90, boil)
        shot = caption(finish(a, h, fr, 1 + .02 * pluck[0]), CAPTION, t, (255, 246, 226), start=.6, end=3.6, y=1650)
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
