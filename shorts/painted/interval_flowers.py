"""Interval flowers: two linked arms paint a musical interval.

Arm 1 turns q times while arm 2 turns p times the other way, so the tip draws a
closed flower with p + q petals. The same p : q is the interval you hear and
the cross-rhythm of the two hands.
"""
import sys

import numpy as np

from shorts.common import synth as S
from shorts.common.hud import GOLD, IVORY, hud
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.painted.brush import daub, fade, finish, night, stroke

NAME = "interval_flowers"
PASS = 2.0                      # seconds for one closed flower
SCALES = [1.0, .78, .56, .34]   # four nested passes
CX, CY = W / 2, 850
R1, R2 = 207, 233
FLOWERS = [  # p, q, root note, chord
    (2, 1, 45, [57, 60, 64]),
    (3, 2, 41, [53, 57, 60]),
    (4, 3, 48, [55, 60, 64]),
    (5, 4, 43, [55, 59, 62]),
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
    for f, (p, q, root, chord) in enumerate(FLOWERS):
        t0 = f * SECTION
        m.add(S.pad([root + 12] + chord, SECTION), t0, .5, 0, .5)
        # The interval itself, held: root and root * p / q.
        up = 12 * np.log2(p / q)
        for b in range(4):
            m.add(S.bass(root, .9), t0 + b * PASS, .8, 0, .05)
            m.add(S.kalimba(root + 24), t0 + b * PASS, .35, -.3, .5)
            m.add(S.kalimba(root + 24 + up), t0 + b * PASS, .35, .3, .5)
    for t, kind, f, k, i in events():
        p, q, root, chord = FLOWERS[f]
        if kind == "petal":
            deg = (i * 2 + k) % 10
            n = root + 24 + scale[deg % 5] + 12 * (deg // 5)
            m.add(S.marimba(n), t, .62, .5 * np.sin(i * 2 * np.pi * q / (p + q)), .35)
            if k == 3:
                m.add(S.bell(n + 12), t, .16, 0, .6)
        elif kind == "arm1":
            m.add(S.thud(64, 1.2), t, .42 if i == 0 else .3, 0, .2)
        elif kind == "arm2":
            m.add(S.wood(760), t, .22, .35, .4)
        else:
            m.add(S.thud(50, 1.6), t, .7, 0, .4)
    m.write(path)


def video(path, stills=None):
    w = None if stills else Writer(path)
    base, bh = night()
    img, hgt = base.copy(), bh.copy()
    dots = [e for e in events() if e[1] == "petal"]
    ivory, gold = np.asarray(IVORY, float), np.asarray(GOLD, float)
    s = 0.0
    # One silent lap of the last flower first, so frame 0 follows from the last frame.
    for fr in range(-int(SECTION * FPS), int(round(DUR * FPS))):
        t = (fr / FPS) % DUR
        f = int(t / SECTION + 1e-9)
        p, q, *_ = FLOWERS[f]
        tl = t - f * SECTION
        k = min(int(tl / PASS + 1e-9), 3)
        sc, u0 = SCALES[k], tl / PASS - k
        if tl < WIPE:
            fade(img, hgt, base, bh, .16)
        el, tip = curve(p, q, u0 + np.linspace(0, 1, 11) / (FPS * PASS), sc)
        s = stroke(img, hgt, np.stack([CX + tip.real, CY + tip.imag], 1), 4.2, ivory * (.86 - .13 * k), s, 26, k + 4 * f)
        if fr < 0 or (stills is not None and fr not in stills):
            continue
        a, h = img.copy(), hgt.copy()
        boil = (fr // 5) % 7
        ago = min([t - e[0] for e in dots if e[0] <= t + 1e-9] or [9])
        pop = np.exp(-ago / .12)
        # The freshest part of the line is gold and thins out behind the tip.
        back = min(tl - k * PASS, .55)
        e2, tail = curve(p, q, u0 - np.linspace(back, 0, 70) / PASS, sc)
        stroke(a, h, np.stack([CX + tail.real, CY + tail.imag], 1), np.linspace(.6, 6.5, 70), gold, s, 34, boil)
        C, E, T = np.array([CX, CY]), np.array([CX + el[0].real, CY + el[0].imag]), np.array([CX + tip[0].real, CY + tip[0].imag])
        stroke(a, h, np.linspace(C, E, 12), 2.4, ivory * .55, boil * 19, 24, boil)
        stroke(a, h, np.linspace(E, T, 12), 2.4, ivory * .55, boil * 23, 24, boil + 1)
        daub(a, h, *C, 7, ivory * .8, 0, 95, boil)
        daub(a, h, *E, 9, ivory * .8, 0, 95, boil + 1)
        daub(a, h, *T, 15 + 15 * pop, gold, 2 * np.pi * q * u0, 95, boil + 2)
        for e in dots:                     # each petal tip rings out as a small gold mark
            if e[2] == f and 0 <= t - e[0] < 1.2:
                _, z = curve(p, q, [(e[0] - f * SECTION) / PASS - e[3]], SCALES[e[3]])
                g = np.exp(-(t - e[0]) / .3)
                if g > .05:
                    daub(a, h, CX + z[0].real, CY + z[0].imag, 4 + 13 * g, gold, 0, 90, boil)
        out = hud(finish(a, h, fr), "Two rhythms", "draw one flower", "BEATS", f"{p} : {q}", t / DUR)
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
