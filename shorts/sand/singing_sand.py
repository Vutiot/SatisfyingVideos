"""Singing sand: 60,000 grains on a vibrating plate find its still lines.

The plate's shape at each note is u = cos(a pi x) cos(b pi y) +- cos(b pi x) cos(a pi y).
Grains are shaken wherever the plate moves and rest where u = 0. The pitch
follows the plate's frequency, which grows with a^2 + b^2.
"""
import cv2
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from shorts.common import synth as S
from shorts.common.hud import BLACK, GOLD, IVORY, hud
from shorts.common.video import FPS, H, W, Writer, mux, out_dir

NAME = "singing_sand"
HOLD = 2.0
UNIT, X0, Y0, NY = 440.0, 100.0, 412.0, 2     # the plate is 2 x 2 units
MODES = [(1, 2, 1), (1, 2, -1), (1, 3, -1), (2, 3, 1), (1, 4, -1), (2, 4, 1), (3, 4, -1), (2, 5, 1),
         (3, 5, -1), (4, 5, 1), (3, 5, 1), (2, 5, -1), (3, 4, 1), (1, 4, 1), (2, 3, -1), (1, 3, 1)]
DUR = HOLD * len(MODES)
GRAINS = 60_000
SCALE = [0, 3, 5, 7, 10]
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]

def pitch(a, b):
    """Plate frequency, rounded to A minor pentatonic."""
    n = 12 * np.log2((a * a + b * b) / 5)
    allowed = [s + 12 * o for o in range(4) for s in SCALE]
    return 57 + min(allowed, key=lambda s: abs(s - n))


def audio(path):
    m = S.Mix(DUR)
    beat = HOLD / 4
    for i, (a, b, sg) in enumerate(MODES):
        t = i * HOLD
        n = pitch(a, b)
        root, ch = CHORDS[i // 2 % 4]
        # The plate: a bowed metal tone with a struck start.
        tt = np.arange(int(2.3 * S.SR)) / S.SR
        f = S.midi(n)
        env = np.minimum(1, tt / .03) * np.exp(-tt / 1.0)
        tone = sum(g * np.sin(2 * np.pi * f * r * tt + 1.5 * np.sin(2 * np.pi * 5 * tt) * .02 * r)
                   for r, g in ((1, 1), (2.01, .35), (3.98, .12))) * env
        m.add(S._fade(tone, .01, .1), t, .34, 0, .6)
        m.add(S.bell(n + 12), t, .5, .2, .6)
        m.add(S.marimba(n), t, .8, -.2, .4)
        m.add(S.thud(52, 1.4), t, .75, 0, .25)
        m.add(S.pad([x for x in ch[:3]], HOLD), t, .45, 0, .5)
        m.add(S.bass(root, 1.6), t, .55, 0, .05)
        for j in (2, 3, 5, 6):
            m.add(S.kalimba(ch[(j * 3 + i) % 4] + 12), t + j * beat / 2, .26, .6 * (-1) ** j, .5)
        # Grains landing: a burst of patter that settles.
        d = 1.1
        nz = S.band(S.noise(d), 3000, 12000)
        gr = (np.random.default_rng(i).random(len(nz)) < .02 * np.exp(-np.arange(len(nz)) / S.SR / .3))
        m.add(S._fade(nz * np.convolve(gr, np.exp(-np.arange(200) / 30.), "same")), t + .1, .2, .1, .25)
    m.write(path)


@njit(cache=True, fastmath=True)
def step(P, V, a, b, sg, sg_t, thr, dt, unit):
    """One frame. sg_t: seconds since the note started."""
    pi = np.pi
    drive = np.exp(-sg_t / .55)
    for i in range(P.shape[0]):
        # Height above the plate (ballistic hop).
        if P[i, 2] > 0 or V[i, 2] > 0:
            V[i, 2] -= 3400 * dt
            P[i, 2] += V[i, 2] * dt
            P[i, 0] += V[i, 0] * dt
            P[i, 1] += V[i, 1] * dt
            if P[i, 2] <= 0:
                P[i, 2] = 0
                V[i, 2] = -.32 * V[i, 2] if V[i, 2] < -260 else 0
        elif np.random.random() < .035:       # the ringing plate keeps the sand fizzing
            V[i, 2] = 110 + 230 * np.random.random()
            V[i, 0] = V[i, 1] = 0.0
        x, y = P[i, 0], P[i, 1]
        ca, cb, sa, sb = np.cos(a * pi * x), np.cos(b * pi * x), np.sin(a * pi * x), np.sin(b * pi * x)
        da, db, ta, tb = np.cos(a * pi * y), np.cos(b * pi * y), np.sin(a * pi * y), np.sin(b * pi * y)
        u = ca * db + sg * cb * da
        if abs(u) > thr[i]:
            gx = pi * (-a * sa * db - sg * b * sb * da)
            gy = pi * (-b * ca * tb - sg * a * cb * ta)
            g2 = gx * gx + gy * gy + 1.5
            goal = u - (thr[i] if u > 0 else -thr[i]) * .8
            vx, vy = -goal * gx / g2, -goal * gy / g2
            k = min(1.0, dt * (3.0 + 5.0 * drive))
            j = .010 * min(1.0, abs(u)) * (.35 + drive)
            P[i, 0] = x + vx * k + j * np.random.normal()
            P[i, 1] = y + vy * k + j * np.random.normal()
        P[i, 0] = min(1.999, max(.001, 2 - abs(2 - abs(P[i, 0]))))
        P[i, 1] = min(1.999, max(.001, 2 - abs(2 - abs(P[i, 1]))))


@njit(cache=True)
def kick(P, V, a, b, sg, power):
    pi = np.pi
    for i in range(P.shape[0]):
        x, y = P[i, 0], P[i, 1]
        u = np.cos(a * pi * x) * np.cos(b * pi * y) + sg * np.cos(b * pi * x) * np.cos(a * pi * y)
        V[i, 2] = power * (.12 + .88 * min(1.0, abs(u))) * np.random.random() ** .7
        side = 9e-4 * V[i, 2] if power > 900 else 5e-5 * V[i, 2]
        V[i, 0] = side * np.random.normal()
        V[i, 1] = side * np.random.normal()


@njit(cache=True, fastmath=True)
def heap(P, n, unit):
    d = np.zeros((n[0], n[1]), np.float32)
    for i in range(P.shape[0]):
        if P[i, 2] < 6:
            d[min(n[0] - 1, int(P[i, 1] * unit / 4)), min(n[1] - 1, int(P[i, 0] * unit / 4))] += 1
    return d


@njit(cache=True, fastmath=True)
def draw(img, P, order, still, moving, rnd, sx, sy, unit, x0, y0):
    hh, ww = img.shape[0], img.shape[1]
    for i in order:
        z = P[i, 2]
        X, Y = int(x0 + P[i, 0] * unit), int(y0 + P[i, 1] * unit - z)
        s = 2 + (rnd[i] > .8)
        if not (0 <= X < ww - s and 0 <= Y < hh - s):
            continue
        gy, gx = min(sx.shape[0] - 1, int(P[i, 1] * unit / 4)), min(sx.shape[1] - 1, int(P[i, 0] * unit / 4))
        lit = (.62 + .55 * rnd[i]) * (1 + (0.0 if z > 6 else max(-.5, min(.5, sx[gy, gx] + sy[gy, gx]))))
        f = min(1.0, z / 24.0)
        for c in range(3):
            v = (still[c] * (1 - f) + moving[c] * f) * lit
            vv = np.uint8(min(255.0, v))
            hi = np.uint8(min(255.0, v * 1.25))
            for q in range(s):
                for r in range(s):
                    img[Y + q, X + r, c] = hi if q == 0 and r == 0 else vv


def frame():
    """Empty black with four hairline corners where the plate ends."""
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BLACK
    x0, y0, x1, y1 = int(X0) - 14, int(Y0) - 14, int(X0 + 2 * UNIT) + 14, int(Y0 + NY * UNIT) + 14
    for x, dx in ((x0, 1), (x1, -1)):
        for y, dy in ((y0, 1), (y1, -1)):
            cv2.line(img, (x, y), (x + 34 * dx, y), (112, 90, 52), 2)
            cv2.line(img, (x, y), (x, y + 34 * dy), (112, 90, 52), 2)
    return img


def video(path, stills=None):
    w = None if stills else Writer(path)
    base = frame()
    r = np.random.default_rng(1)
    P = np.zeros((GRAINS, 3), np.float64)
    P[:, 0], P[:, 1] = r.random(GRAINS) * 2, r.random(GRAINS) * NY
    V = np.zeros_like(P)
    thr = .02 + .13 * r.random(GRAINS) ** 1.3
    rnd = r.random(GRAINS).astype(np.float32)
    order = np.arange(GRAINS)
    per = int(round(HOLD * FPS))
    # Two silent figures first, so the opening frame matches the closing one.
    for fr in range(-2 * per, len(MODES) * per):
        i, j = (fr // per) % len(MODES), fr % per
        a, b, sg = MODES[i]
        t = j / FPS
        if j == 0:
            kick(P, V, a, b, sg, 950)
        if j == per // 2:
            kick(P, V, a, b, sg, 560)
        if j in (3 * per // 8, 3 * per // 4):
            kick(P, V, a, b, sg, 430)
        step(P, V, a, b, sg, t, thr, 1 / FPS, UNIT)
        if fr < 0 or (stills is not None and fr not in stills):
            continue
        img = base.copy()
        d = np.sqrt(gaussian_filter(heap(P, (int(NY * UNIT / 4), int(2 * UNIT / 4)), UNIT), 1.3))
        sy, sx = np.gradient(d)
        draw(img, P, order, np.array(IVORY, float), np.array(GOLD, float) * 1.05, rnd, sx * .6, sy * .6, UNIT, X0, Y0)
        n = pitch(a, b)
        name = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[n % 12] + str(n // 12 - 1)
        shot = hud(img, "What does a note", "look like?", "NOTE", name, fr / FPS / DUR)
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
