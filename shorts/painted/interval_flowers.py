"""Interval flowers: two linked arms paint a musical interval.

Arm 1 turns q times while arm 2 turns p times the other way, so the tip draws a
closed flower with p + q petals. The same p : q is the interval you hear and
the cross-rhythm of the two hands.
"""
import sys

import numpy as np

from shorts.common import synth as S
from shorts.common.caption import caption
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.painted.brush import BRISTLE, daub, finish, splatter, stroke, wash

NAME = "interval_flowers"
PASS = 2.0                      # seconds for one closed flower
SCALES = [1.0, .78, .56, .34]   # four nested passes
CX, CY = W / 2, 800
R1, R2 = 232, 262
CAPTION = "2 beats against 1 = 3 petals"
FLOWERS = [  # p, q, paper, inks, root note, chord
    (2, 1, (24, 40, 74), [(255, 196, 61), (255, 122, 72), (247, 236, 214), (239, 71, 111)], 45, [57, 60, 64]),
    (3, 2, (246, 226, 190), [(214, 40, 57), (29, 87, 135), (247, 127, 0), (22, 105, 93)], 41, [53, 57, 60]),
    (4, 3, (17, 82, 76), [(255, 209, 102), (250, 240, 215), (255, 107, 107), (138, 220, 196)], 48, [55, 60, 64]),
    (5, 4, (92, 28, 66), [(255, 159, 28), (92, 214, 214), (255, 232, 200), (255, 84, 112)], 43, [55, 59, 62]),
]
SECTION = PASS * len(SCALES)
DUR = SECTION * len(FLOWERS)
WIPE = .42


def curve(p, q, u, scale):
    """Tip and elbow for u in turns of the closed figure."""
    a = 2 * np.pi * np.asarray(u) - np.pi / 2
    r1, r2 = R1 * scale, R2 * scale
    el = r1 * np.exp(1j * (q * a))
    tip = el + r2 * np.exp(-1j * (p * a + (p + q) * np.pi / 2))
    return el, tip


def petals(p, q):
    """Times (in turns) when the tip is furthest from the centre."""
    u = np.linspace(0, 1, 20001)[:-1]
    r = np.abs(curve(p, q, u, 1)[1])
    k = (r >= np.roll(r, 1)) & (r > np.roll(r, -1))
    return u[k]


def events():
    ev = []
    for f, (p, q, *_r) in enumerate(FLOWERS):
        for k in range(len(SCALES)):
            t0 = f * SECTION + k * PASS
            ev += [(t0 + u * PASS, "petal", f, k, i) for i, u in enumerate(petals(p, q))]
            ev += [(t0 + i * PASS / q, "arm1", f, k, i) for i in range(q)]
            ev += [(t0 + i * PASS / p, "arm2", f, k, i) for i in range(p)]
        ev.append((f * SECTION, "sweep", f, 0, 0))
    return sorted(ev)


def audio(path):
    m = S.Mix(DUR)
    scale = [0, 2, 4, 7, 9]
    for f, (p, q, _pa, _in, root, chord) in enumerate(FLOWERS):
        t0 = f * SECTION
        m.add(S.pad([root + 12] + chord, SECTION), t0, .5, 0, .5)
        # The interval itself, held: root and root * p / q.
        up = 12 * np.log2(p / q)
        for b in range(4):
            m.add(S.bass(root, .9), t0 + b * PASS, .8, 0, .05)
            m.add(S.kalimba(root + 24), t0 + b * PASS, .35, -.3, .5)
            m.add(S.kalimba(root + 24 + up), t0 + b * PASS, .35, .3, .5)
    for t, kind, f, k, i in events():
        p, q, _a, _b, root, chord = FLOWERS[f]
        if kind == "petal":
            deg = (i * 2 + k) % 10
            n = root + 24 + scale[deg % 5] + 12 * (deg // 5)
            m.add(S.marimba(n), t, .62, .5 * np.sin(i * 2 * np.pi * q / (p + q)), .35)
            if k == 3:
                m.add(S.bell(n + 12), t, .16, 0, .6)
        elif kind == "arm1":
            m.add(S.kick(), t, .75 if i == 0 else .5, 0, .04)
        elif kind == "arm2":
            m.add(S.wood(760), t, .5, .35, .2)
        else:
            m.add(S.hiss(WIPE + .1, 700, 5000), t, 1.5, 0, .25)
            m.add(S.thud(60), t, .8, 0, .2)
    for i in range(int(DUR / .25)):
        m.add(S.shaker(), i * .25, .5 if i % 2 else .28, -.35, .1)
    m.write(path)


def video(path, stills=None):
    w = None if stills else Writer(path)
    rng = np.random.default_rng(2)
    sheets = [wash(f[2], seed=9 * i) for i, f in enumerate(FLOWERS)]
    dots = [e for e in events() if e[1] == "petal"]
    n = int(round(DUR * FPS))
    img = hgt = None
    s = 0.0
    SUB = 10
    # One silent lap of the last flower first, so frame 0 follows from the last frame.
    for fr in range(-int(SECTION * FPS), n):
        t = (fr / FPS) % DUR
        f = int(t / SECTION + 1e-9)
        p, q, paper, inks, *_ = FLOWERS[f]
        tl = t - f * SECTION
        k = min(int(tl / PASS + 1e-9), 3)
        if img is None:
            img, hgt = (a.copy() for a in sheets[f])
        ink, sc = inks[k], SCALES[k]
        u0 = tl / PASS - k
        # A wide brush sweeps the next sheet over the old flower.
        if tl < WIPE:
            a = min(1, (tl + 1 / FPS) / WIPE)
            edge = int(H * (1 - (1 - a) ** 2))
            prev = int(H * (1 - (1 - max(0, tl / WIPE)) ** 2))
            xs = np.arange(W)
            rag = (BRISTLE[xs % 256, 40 * f].astype(int) + BRISTLE[(xs // 5) % 256, 9]) // 3 - 80
            yy = np.arange(max(0, prev - 100), H if a >= 1 else min(H, edge + 100))
            mask = yy[:, None] >= (prev + rag[None] if tl > 0 else -1)
            if a < 1:
                mask = mask & (yy[:, None] < edge + rag[None])
            img[yy] = np.where(mask[..., None], sheets[f][0][yy], img[yy])
            hgt[yy] = np.where(mask, sheets[f][1][yy], hgt[yy])
        uu = u0 + np.linspace(0, 1, SUB + 1) / (FPS * PASS)
        el, tip = curve(p, q, uu, sc)
        pts = np.stack([CX + tip.real, CY + tip.imag], 1)
        speed = np.abs(tip[-1] - tip[0])
        wid = 25 * (.55 + .45 * sc) * np.clip(1.25 - speed / 95, .55, 1.15)
        s = stroke(img, hgt, pts, wid, ink, s, 44 - 30 * (u0 % .5), k + 4 * f)
        for e in dots:
            if e[2] == f and e[3] == k and 0 <= (t - e[0]) < 1 / FPS - 1e-6:
                splatter(img, hgt, CX + tip[-1].real, CY + tip[-1].imag, 95, 16, ink, rng, 13)
                daub(img, hgt, CX + tip[-1].real, CY + tip[-1].imag, 38 * (.5 + .5 * sc), ink, rng.uniform(0, 6), 80, fr % 9)
        if fr < 0:
            continue
        if stills is not None and fr not in stills:
            continue
        a, h = img.copy(), hgt.copy()
        boil = (fr // 5) % 7
        C = np.array([CX, CY])
        E = np.array([CX + el[-1].real, CY + el[-1].imag])
        T = pts[-1]
        light = (250, 244, 228) if sum(paper) < 400 else (40, 34, 44)
        ago = min([t - e[0] for e in dots if e[0] <= t + 1e-9] or [9])
        pop = np.exp(-ago / .09)
        ang = 2 * np.pi * q * u0
        ring = C + R1 * sc * np.stack([np.cos(np.linspace(0, 6.3, 60)), np.sin(np.linspace(0, 6.3, 60))], 1)
        stroke(a, h, ring, 3, light, boil * 77, -5, boil)
        stroke(a, h, np.linspace(C, E, 12), 13, light, 0, 50, boil)
        stroke(a, h, np.linspace(E, T, 12), 10, light, 0, 50, boil + 1)
        daub(a, h, *C, 34, inks[(k + 1) % 4], ang, 90, boil)
        daub(a, h, *E, 27, inks[(k + 2) % 4], ang, 90, boil + 1)
        daub(a, h, *T, 36 + 34 * pop, light, ang, 90, boil + 2)
        daub(a, h, *T, 24 + 24 * pop, ink, ang, 95, boil + 3)
        # The two hands of the rhythm: q beats above, p beats below.
        for row, m in ((0, q), (1, p)):
            for i in range(m):
                since = (u0 - i / m) % 1 * PASS
                hit = np.exp(-since / .16)
                x = CX + (i - (m - 1) / 2) * 640 / m
                daub(a, h, x, 1405 + 88 * row, 20 + 20 * hit, inks[row] if since < PASS / m else light, .4, 85, i + boil)
        out = caption(finish(a, h, fr, 1 + .05 * pop), CAPTION, t, light)
        if stills is not None:
            yield fr, out
        else:
            w.write(out)
    if w:
        w.close()


def main():
    d = out_dir(NAME)
    audio(d / "sound.wav")
    list(video(d / "picture.mp4"))
    mux(d / "picture.mp4", d / "sound.wav", d / f"{NAME}.mp4")


if __name__ == "__main__":
    sys.exit(main())
