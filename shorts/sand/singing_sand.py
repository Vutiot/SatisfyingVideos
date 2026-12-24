"""Singing sand: 170,000 grains on a vibrating plate find its still lines.

The plate's shape at each note is u = cos(a pi x) cos(b pi y) +- cos(b pi x) cos(a pi y).
Grains are shaken wherever the plate moves and rest where u = 0. The pitch
follows the plate's frequency, which grows with a^2 + b^2.
"""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from shorts.common import synth as S
from shorts.common.caption import caption
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.sand.grains import GRIT

NAME = "singing_sand"
HOLD = 2.0
UNIT, X0, Y0 = 500.0, 40.0, 190.0          # the plate is 2 x 3 units
MODES = [(1, 2, 1), (1, 2, -1), (1, 3, -1), (2, 3, 1), (1, 4, -1), (2, 4, 1), (3, 4, -1), (2, 5, 1),
         (3, 5, -1), (4, 5, 1), (3, 5, 1), (2, 5, -1), (3, 4, 1), (1, 4, 1), (2, 3, -1), (1, 3, 1)]
DUR = HOLD * len(MODES)
CAPTION = "Each note draws its own shape"
GRAINS = 170_000
SCALE = [0, 3, 5, 7, 10]
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (43, [55, 59, 62, 67])]
PALS = np.array([[(255, 92, 88), (255, 190, 70), (255, 226, 120)], [(60, 214, 196), (120, 240, 140), (236, 246, 120)],
                 [(255, 104, 168), (255, 160, 90), (255, 226, 150)], [(88, 168, 255), (130, 236, 236), (196, 160, 255)]], np.float32)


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
        m.add(S.kick(), t, 1.0, 0, .08)
        m.add(S.snap(), t + 2 * beat, .5, 0, .2)
        m.add(S.kick(), t + 1.5 * beat, .5, 0, .05)
        m.add(S.pad([x for x in ch[:3]], HOLD), t, .45, 0, .5)
        for j in (0, 1.5, 3):
            m.add(S.bass(root, .5), t + j * beat, .7, 0, .03)
        for j in range(1, 8):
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
            V[i, 2] -= 5200 * dt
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
        P[i, 1] = min(2.999, max(.001, 3 - abs(3 - abs(P[i, 1]))))


@njit(cache=True)
def kick(P, V, a, b, sg, power):
    pi = np.pi
    for i in range(P.shape[0]):
        x, y = P[i, 0], P[i, 1]
        u = np.cos(a * pi * x) * np.cos(b * pi * y) + sg * np.cos(b * pi * x) * np.cos(a * pi * y)
        V[i, 2] = power * (.12 + .88 * min(1.0, abs(u))) * np.random.random() ** .7
        side = 5.5e-4 * V[i, 2] if power > 1000 else 5e-5 * V[i, 2]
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
def draw(img, P, order, pal, rnd, sx, sy, unit, x0, y0, flash):
    hh, ww = img.shape[0], img.shape[1]
    for i in range(P.shape[0]):                       # shadows first
        z = P[i, 2]
        X, Y = int(x0 + P[i, 0] * unit + 2 + .35 * z), int(y0 + P[i, 1] * unit + 2 + .35 * z)
        if 0 <= X < ww - 2 and 0 <= Y < hh - 2:
            for q in range(2):
                for r in range(2):
                    for c in range(3):
                        img[Y + q, X + r, c] = np.uint8(img[Y + q, X + r, c] * .62)
    for i in order:
        z = P[i, 2]
        X, Y = int(x0 + P[i, 0] * unit), int(y0 + P[i, 1] * unit - z)
        s = 2 + (rnd[i] > .72) + int(z > 60)
        if not (0 <= X < ww - s and 0 <= Y < hh - s):
            continue
        gy, gx = min(sx.shape[0] - 1, int(P[i, 1] * unit / 4)), min(sx.shape[1] - 1, int(P[i, 0] * unit / 4))
        lit = (.62 + .55 * rnd[i]) * (1 + (0.0 if z > 6 else max(-.45, min(.5, sx[gy, gx] + sy[gy, gx])))) * flash
        t = min(.999, max(0.0, P[i, 1] / 3 * .75 + .25 * rnd[(i * 7) % len(rnd)])) * 2
        k = int(t)
        f = t - k
        for c in range(3):
            v = (pal[k, c] * (1 - f) + pal[k + 1, c] * f) * lit
            vv = np.uint8(min(255.0, v))
            hi = np.uint8(min(255.0, v * 1.25))
            for q in range(s):
                for r in range(s):
                    img[Y + q, X + r, c] = hi if q == 0 and r == 0 else vv


def plate():
    """Dark brushed steel, with a table around it."""
    r = np.random.default_rng(8)
    brush = gaussian_filter(r.standard_normal((H, W)), (.7, 60), mode="wrap")
    brush /= brush.std()
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.empty((H, W, 3), np.float32)
    img[:] = (20, 16, 26)
    img += (GRIT * 1.6)[..., None]
    x1, y1 = X0 + 2 * UNIT, Y0 + 3 * UNIT
    on = (xx >= X0 - 8) & (xx < x1 + 8) & (yy >= Y0 - 8) & (yy < y1 + 8)
    sh = gaussian_filter(on.astype(np.float32), 26)
    img *= (1 - .7 * np.roll(sh, (18, 14), (0, 1)))[..., None]
    sheen = 1 + .55 * np.exp(-(((xx * .8 + yy * .45) - 760) / 260.) ** 2)
    metal = (44 + 5 * brush) * sheen
    img[on] = (metal[..., None] * np.array([.92, .98, 1.18]))[on]
    edge = on & ~((xx >= X0 - 4) & (xx < x1 + 4) & (yy >= Y0 - 4) & (yy < y1 + 4))
    img[edge] = (132, 140, 160)
    return np.clip(img, 0, 255).astype(np.uint8)


def video(path, stills=None):
    w = None if stills else Writer(path)
    base = plate()
    r = np.random.default_rng(1)
    P = np.zeros((GRAINS, 3), np.float64)
    P[:, 0], P[:, 1] = r.random(GRAINS) * 2, r.random(GRAINS) * 3
    V = np.zeros_like(P)
    thr = .02 + .13 * r.random(GRAINS) ** 1.3
    rnd = r.random(GRAINS).astype(np.float32)
    order = np.arange(GRAINS)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    px, py = (xs - X0) / UNIT, (ys - Y0) / UNIT
    inside = (px >= 0) & (px < 2) & (py >= 0) & (py < 3)
    per = int(round(HOLD * FPS))
    # Two silent figures first, so the opening frame matches the closing one.
    for fr in range(-2 * per, len(MODES) * per):
        i, j = (fr // per) % len(MODES), fr % per
        a, b, sg = MODES[i]
        t = j / FPS
        if j == 0:
            kick(P, V, a, b, sg, 1500)
            u = (np.cos(a * np.pi * px) * np.cos(b * np.pi * py) + sg * np.cos(b * np.pi * px) * np.cos(a * np.pi * py)) * inside
        if j == per // 2:
            kick(P, V, a, b, sg, 760)
        if j in (3 * per // 8, 3 * per // 4):
            kick(P, V, a, b, sg, 430)
        step(P, V, a, b, sg, t, thr, 1 / FPS, UNIT)
        if fr < 0 or (stills is not None and fr not in stills):
            continue
        glow = .9 * np.exp(-t / .22) * np.cos(2 * np.pi * 7 * t)
        img = np.clip(base * (1 + glow * u[..., None]), 0, 255).astype(np.uint8) if abs(glow) > .01 else base.copy()
        d = np.sqrt(gaussian_filter(heap(P, (int(3 * UNIT / 4), int(2 * UNIT / 4)), UNIT), 1.3))
        sy, sx = np.gradient(d)
        k = min(1, t / .25)
        pal = PALS[i // 2 % 4] * k + PALS[((i - 1) % len(MODES)) // 2 % 4] * (1 - k)
        draw(img, P, order, pal, rnd, sx * .55, sy * .55, UNIT, X0, Y0, 1 + .25 * np.exp(-t / .12))
        shot = caption(img, CAPTION, fr / FPS, (255, 250, 238), y=112)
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
