"""One fractal, one knob: three copies of the shape, shrunk and turned by the same angle.

z -> r e^(i a) z + corner. At a = 0 this is the Sierpinski triangle; at 30 degrees
the pieces lock into a tile with a fractal coast. One full turn brings it back.
"""
from functools import lru_cache

import numpy as np

from shorts.common import chalk as C
from shorts.common import synth as S

NAME, DUR, N, DEPTH = "one_turn", 28.0, 110_000, 13
_r = np.random.default_rng(2)
CODE = _r.integers(0, 3, (N, DEPTH))
LIT = (.45 + .55 * _r.random(N)).astype(np.float32)
SIZE = (.75 + .75 * _r.random(N) ** 3).astype(np.float32)
V = np.exp(1j * (np.arange(3) * 2 * np.pi / 3 - np.pi / 2))
STEPS = 16                                # sixteen bars' worth of turns, 22.5 degrees each
CHORDS = [(45, [57, 60, 64, 69]), (43, [55, 59, 62, 67]), (41, [57, 60, 65, 69]), (40, [55, 59, 64, 67])]


def angle(t):
    """Steady turn with a push on every step."""
    b = t / DUR * STEPS
    s = np.floor(b)
    f = b - s
    return 2 * np.pi * (s + .5 * f + .5 * C.ease(f * 1.4)) / STEPS


def cloud(t):
    a = angle(t)
    r = .5 + .077 * np.sin(3 * a) ** 2
    k = r * np.exp(1j * a)
    z = np.zeros(N, complex)
    for j in range(DEPTH - 1, -1, -1):
        z = k * z + V[CODE[:, j]]
    return z


@lru_cache(None)
def fit():
    s = np.array([np.quantile(np.abs(cloud(i * DUR / 240)[:9000]), .999) for i in range(240)])
    k = np.exp(-np.arange(-12, 13) ** 2 / 40)
    s = np.convolve(np.r_[s[-12:], s, s[:12]], k / k.sum(), "valid")
    return s


def labels(t):
    return "One triangle,", "one slow turn", "TURN", f"{np.degrees(angle(t)):.0f}°", t / DUR


def frame(t):
    img = C.blank()
    i = t / DUR * 240
    s = fit()
    s = s[int(i) % 240] * (1 - i % 1) + s[(int(i) + 1) % 240] * (i % 1)
    z = cloud(t) * 455 / s
    b = t / DUR * STEPS
    third = int(b) % 3                    # the gold third moves on with each push
    fade = min(1, (b % 1) / .25)
    g = (CODE[:, 0] == third) * fade + (CODE[:, 0] == (third - 1) % 3) * (1 - fade)
    if b < .25:                           # the loop closes from step 15 to step 0
        g = (CODE[:, 0] == 0) * 1.0
    C.dots(img, C.CX + z.real, C.CY + z.imag, SIZE, C.mix(g), LIT)
    return img


def audio(path):
    m = S.Mix(DUR)
    step = DUR / STEPS
    C.bed(m, DUR, 2 * step, CHORDS, step / 2)
    for n in range(STEPS):
        root, ch = CHORDS[n // 2 % 4]
        # The three copies answer each other, one triplet inside the other.
        for j in range(3):
            m.add(S.marimba(ch[j]), n * step + j * step / 3, .6, .6 * (j - 1), .35)
            for q in range(3):
                m.add(S.kalimba(ch[(j + q) % 4] + 12), n * step + (j * 3 + q) * step / 9, .2, .7 * (q - 1), .5)
        m.add(S.bell(ch[n % 4] + 12), n * step, .35, 0, .6)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
