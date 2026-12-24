"""Zen garden: steel balls rake a layered flower into coloured sand.

Each ball follows z = a e^(iqs) + b e^(-ips); the figure has p + q tips and a
note sounds at each tip. At the end a line sweeps the sand smooth again,
which is exactly how the first frame looks.
"""
import cv2
import numpy as np
from numba import njit

from shorts.common import synth as S
from shorts.common.hud import GOLD, IVORY, hud
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.sand.grains import DUNE, GRIT, SPECK, light_sand

NAME = "zen_garden"
BEAT = .5
DUR = 32.0
CX, CY = W / 2, 855.0
# start, seconds, p, q, a, b, balls, ball radius, groove tint
FIGURES = [(0.0, 4.5, 11, 7, 292., 146., 2, 11, .70),
           (4.5, 4.0, 9, 7, 176., 92., 2, 9, 1.0),
           (8.5, 4.5, 17, 1, 380., 50., 2, 9, .52),
           (16.5, 4.0, 13, 11, 268., 170., 3, 10, .70),
           (20.5, 2.5, 8, 7, 134., 78., 3, 8, 1.0),
           (23.0, 4.0, 23, 1, 392., 40., 3, 8, .52)]
# start, end, ground tint left behind
RAKES = [(13.1, 16.2, .01), (27.1, 31.5, .01)]
PAL = np.array([(6, 9, 13), (88, 84, 78), (238, 230, 212), (240, 182, 84)], np.float32)
CHORDS = [(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 59, 62])]
SCALE = [0, 2, 4, 7, 9]


def path(fig, ball, t):
    t0, d, p, q, a, b, balls, *_ = FIGURES[fig]
    s = 2 * np.pi * ((t - t0) / d) / balls * np.ones(1)
    # Balls start at tips that are evenly spread, so together they close the figure.
    s = s + 2 * np.pi * ball / balls
    z = a * np.exp(1j * (q * s - np.pi / 2)) + b * np.exp(-1j * (p * s + np.pi / 2))
    return np.stack([CX + z.real, CY + z.imag], -1)


def tips(fig):
    t0, d, p, q, a, b, balls, *_ = FIGURES[fig]
    return [t0 + i * d * balls / (p + q) for i in range((p + q) // balls)]


@njit(cache=True, fastmath=True)
def plough(h, tint, x, y, r, dx, dy, colour, k):
    """Push a ball-shaped groove into the sand and throw up a rim."""
    hh, ww = h.shape
    R = int(r * 1.9)
    for yy in range(max(0, int(y) - R), min(hh, int(y) + R + 1)):
        for xx in range(max(0, int(x) - R), min(ww, int(x) + R + 1)):
            px, py = xx - x, yy - y
            if px * dx + py * dy > r * .3:
                continue
            u = abs(-px * dy + py * dx) / r
            a = px * dx + py * dy
            if a < -r * 1.2 or u > 1.75:
                continue
            if u < 1:
                want = -r * .62 * (1 - u * u) ** .8
                w = k
                tint[yy, xx] += (colour - .14 * u - tint[yy, xx]) * k
            else:
                v = (u - 1) / .75
                want = r * .27 * np.sin(np.pi * min(1.0, v + .12)) + h[yy, xx] * .5 * v
                w = k * (1 - v) ** .7
            h[yy, xx] += (want - h[yy, xx]) * w


def audio(path_):
    m = S.Mix(DUR)
    bar = 2.0
    for b in range(16):
        root, ch = CHORDS[b % 4]
        m.add(S.pad(ch, bar), b * bar, .5, 0, .5)
        for j in (0, 2):
            m.add(S.bass(root, .7), b * bar + j * BEAT, .65, 0, .05)
    for f, fig in enumerate(FIGURES):
        for i, t in enumerate(tips(f)):
            root, _ = CHORDS[int(t / bar) % 4]
            deg = [0, 2, 4, 3, 5, 2, 4, 6, 3][i % 9]
            n = root + 24 + SCALE[deg % 5] + 12 * (deg // 5)
            m.add(S.kalimba(n), t, .95, -.5, .45)
            m.add(S.kalimba(n + 12), t + .012, .5, .5, .45)
            m.add(S.marimba(n - 12), t, .35, 0, .3)
        m.add(S.thud(56, 1.3), fig[0], .6, 0, .35)
    # Rolling: soft sand noise that swells between tips.
    for f, fig in enumerate(FIGURES):
        d = fig[1]
        t = np.arange(int(d * S.SR)) / S.SR
        step = d * fig[6] / (fig[2] + fig[3])
        env = .35 + .65 * np.sin(np.pi * ((t / step) % 1)) ** 2
        m.add(S.hiss(d, 1800, 9000) * env, fig[0], .4, 0, .1)
    for r0, r1, _ in RAKES:
        d = r1 - r0
        t = np.arange(int(d * S.SR)) / S.SR
        m.add(S.hiss(d, 700, 8000) * np.sin(np.pi * t / d) ** .6, r0, .9, 0, .2)
        for i in range(20):
            m.add(S.kalimba(57 + 12 * (i // 5) + SCALE[i % 5]), r0 + i * d / 20, .28 + .01 * i, i / 10 - 1, .5)
    m.write(path_)


def marble(img, x, y, r, vx, vy):
    """A polished gold ball with a cast shadow."""
    sh = np.zeros((int(r * 5),) * 2, np.float32)
    c = sh.shape[0] // 2
    cv2.ellipse(sh, (int(c + r * .55), int(c + r * .6)), (int(r * 1.15), int(r * .95)), 45, 0, 360, .65, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), r * .22)
    yy, xx = np.mgrid[0:sh.shape[0], 0:sh.shape[1]].astype(np.float32) - c
    X, Y = int(x) - c, int(y) - c
    fx, fy = xx - (x - int(x)), yy - (y - int(y))
    d2 = (fx ** 2 + fy ** 2) / r ** 2
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    nx, ny = fx / r, fy / r
    ry = 2 * nz * ny
    base = np.where(ry < .05, 232 + 40 * ry, 70 + 150 * np.clip(ry, 0, 1))[..., None] * np.array([1.06, .84, .47])
    base += np.clip(ry, 0, 1)[..., None] * np.array([40, 26, 6])
    spec = np.exp(-((nx + .42) ** 2 + (ny + .45) ** 2) / .02)[..., None] * 255
    ball = np.clip(base * (.5 + .5 * nz[..., None]) + spec, 0, 255)
    al = np.clip((1 - np.sqrt(d2)) * r, 0, 1)[..., None]
    y0, y1, x0, x1 = max(0, Y), min(H, Y + len(sh)), max(0, X), min(W, X + len(sh))
    if y1 <= y0 or x1 <= x0:
        return
    s = np.s_[y0 - Y:y1 - Y, x0 - X:x1 - X]
    p = img[y0:y1, x0:x1] * (1 - sh[s])[..., None]
    img[y0:y1, x0:x1] = (p * (1 - al[s]) + ball[s] * al[s]).astype(np.uint8)


def video(path_, stills=None):
    w = None if stills else Writer(path_)
    flat = (DUNE * 1.5).astype(np.float32)

    def ground(c):
        return (c + np.clip(.006 * DUNE, -.02, .02) ).astype(np.float32)

    grounds = [ground(c) for *_, c in RAKES]
    still_tint = grounds[-1]
    h, tint = flat.copy(), still_tint.copy()
    out = np.empty((H, W, 3), np.uint8)
    SUB = 14
    for fr in range(int(round(DUR * FPS))):
        t = fr / FPS
        balls, flying = [], []
        pulse = 0.0
        for f, (t0, d, p, q, a, b, nb, r, col) in enumerate(FIGURES):
            if t0 <= t < t0 + d:
                for k in range(nb):
                    z = path(f, k, t + np.arange(SUB + 1) / SUB / FPS)
                    for j in range(SUB):
                        v = z[j + 1] - z[j]
                        v = v / (np.hypot(*v) + 1e-9)
                        plough(h, tint, *z[j + 1], r, *v, col, .55)
                    balls.append((z[-1], r))
            # Balls drop in just before their first note and leap away after the last.
            z0, z1 = path(f, np.arange(nb), t0), path(f, np.arange(nb), t0 + d)
            for z, q in ((z0, (t0 - t) % DUR / .4), (z1, (t - t0 - d) % DUR / .4)):
                if 0 < q < 1 and not t0 <= t < t0 + d:
                    flying += [(p_, r, q) for p_ in z]
            for tt in tips(f):
                if 0 <= t - tt < .5:
                    pulse = max(pulse, np.exp(-(t - tt) / .1))
        rake = None
        for (r0, r1, _), g in zip(RAKES, grounds):
            if not r0 <= t < r1 + .1:
                continue
            still_tint = g
            x = min(1, (t - r0) / (r1 - r0))
            rake = 400 + 910 * x * x * (3 - 2 * x)      # only the part that holds the flower
            y1 = int(rake) if x < 1 else H
            y0 = max(0, y1 - 260)
            h[:y0], tint[:y0] = flat[:y0], still_tint[:y0]
            if y1 > y0:
                k = np.linspace(1, .55, y1 - y0, dtype=np.float32)[:, None]
                h[y0:y1] += (flat[y0:y1] - h[y0:y1]) * k
                tint[y0:y1] += (still_tint[y0:y1] - tint[y0:y1]) * k
        if stills is not None and fr not in stills:
            continue
        light_sand(h, tint, PAL, GRIT, SPECK, out, .30, 1 + .035 * pulse)
        img = out.copy()
        if rake is not None:
            half = int(430 * min(1, x / .12, (1 - x) / .12))      # the line opens and closes from its centre
            if half > 0:
                cv2.line(img, (W // 2 - half, int(rake)), (W // 2 + half, int(rake)), GOLD, 2, cv2.LINE_AA)
        for z, r in balls:
            marble(img, z[0], z[1] - 2, r * (1 + .06 * pulse), 0, 0)
        for z, r, q in flying:
            up = q * q
            cv2.circle(img, (int(z[0] + r * (.5 + 5 * up)), int(z[1] + r * (.5 + 5 * up))), int(r * (1 + up)), (3, 4, 6), -1, cv2.LINE_AA)
            marble(img, z[0], z[1] - 900 * up, r * (1 + 1.6 * up), 0, 0)
        lap = [f for f in FIGURES if (f[0] < RAKES[0][1]) == (t < RAKES[0][1])]
        total = sum(f[2] + f[3] for f in lap)
        done = sum(f[6] for j, f in enumerate(FIGURES) if f in lap for tt in tips(j) if tt <= t + 1e-6)
        shot = hud(img, "Every petal", "is a note", "PETALS", f"{done} / {total}", t / DUR)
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
