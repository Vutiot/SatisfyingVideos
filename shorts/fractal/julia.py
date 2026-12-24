"""Julia sets of z^2 + c while c walks once around the circle 0.7885 e^(i a).

Lines of equal escape time flow outwards from the set, like ripples; the
set itself is drawn in chalk from the distance estimate.
"""
import cv2
import numpy as np
from numba import njit

from shorts.common import chalk as C
from shorts.common import synth as S
from shorts.common.video import W

NAME, DUR, BAR = "julia", 32.0, 4.0
CHORDS = [(45, [57, 60, 64, 69]), (41, [57, 60, 65, 69]), (48, [55, 60, 64, 67]), (40, [55, 59, 64, 67])]
SCALE = 300.0                             # pixels per unit
SS = 2                                    # drawn at twice the size, then averaged


def angle(t):
    """One turn, pushed forward on every half bar."""
    b = t / DUR * 16
    s = np.floor(b)
    f = b - s
    a = 2 * np.pi * (s + .72 * f + .28 * C.ease(f)) / 16
    # Slow near 180 degrees, where the interior opens and closes within a few degrees.
    return np.pi + a - .8 * np.sin(a)


def at(t):
    return .7885 * np.exp(1j * angle(t))


@njit(cache=True, fastmath=True)
def draw(img, cr, ci, shift, cx, cy, sc, iv, go, half, body):
    """Point symmetry: compute the upper half and mirror it."""
    w = img.shape[1]
    for v in range(half + 1):
        for u in range(w):
            x, y = (u - cx) / sc, (v - half) / sc
            zr, zi, dr, di, n = x, y, 1.0, 0.0, 0
            r2 = zr * zr + zi * zi
            while r2 < 1e4 and n < 260:
                dr, di = 2 * (zr * dr - zi * di), 2 * (zr * di + zi * dr)
                zr, zi = zr * zr - zi * zi + cr, 2 * zr * zi + ci
                r2 = zr * zr + zi * zi
                n += 1
            if n >= 260:
                edge, rip = body, 0.0
            else:
                m = np.sqrt(r2)
                g = np.log(m)
                de = m * g / np.sqrt(dr * dr + di * di + 1e-300) * sc      # distance to the set in pixels
                edge = min(1.0, 1.5 * np.exp(-de / 2.4)) + .10 * np.exp(-de / 52)
                edge *= np.exp(-max(0, n - 70) / 45)        # slow escapes shade over into the still interior
                s = n + 1 - np.log(g / 4.6052) / .693147
                # Ripples: thin lines of equal escape time, moving outwards.
                q = s * 1.0 + shift
                q = abs(q - np.floor(q) - .5) * 2
                far = np.exp(-max(0.0, 4.2 - s) / 1.1)
                wide = de * .693 / 1.0                                     # pixels per unit of s
                rip = max(0.0, 1.0 - (1 - q) * wide * .5 / 3.4) * min(1.0, de / 18) * .62 * far
            for c in range(3):
                z = max(iv[c] * min(1.0, edge), go[c] * rip)
                img[v, u, c] = z
                a, b = 2 * half - v, w - 1 - u
                img[a, b, c] = z


def labels(t):
    return "One number turns,", "everything moves", "ANGLE OF C", f"{np.degrees(angle(t)) % 360:.0f}°", t / DUR


def frame(t):
    img = C.blank()
    c = at(t)
    half = 520 * SS
    big = np.zeros((2 * half + 1, W * SS, 3), np.float32)
    draw(big, c.real, c.imag, t / BAR * 4, (W * SS - 1) / 2, 0.0, SCALE * SS, C.IV, C.GO, half, .10 * np.clip((.25 - abs(c + 1)) / .025, 0, 1))
    img[int(C.CY) - 520:int(C.CY) + 520] = cv2.resize(big[:-1], (W, 1040), interpolation=cv2.INTER_AREA)
    return img


def audio(path):
    m = S.Mix(DUR)
    C.bed(m, DUR, BAR, CHORDS, BAR / 4)
    step = BAR / 16
    for i in range(int(round(DUR / step))):
        t = i * step
        # The melody is the orbit of zero itself, read point by point.
        c = at(np.floor(t / (BAR / 2)) * BAR / 2)
        z = 0j
        for _ in range(i % 8 + 1):
            z = z * z + c
            if abs(z) > 2:
                z = z / abs(z)
        lvl = int(np.clip((z.imag + 1.1) / 2.2 * 8, 0, 7))
        ch = CHORDS[int(t / BAR + 1e-9) % 4][1]
        m.add(S.kalimba(ch[lvl % 4] + 12 * (lvl // 4)), t, .42 if i % 4 == 0 else .28, float(np.clip(z.real, -.8, .8)), .5)
        if i % 8 == 0:
            m.add(S.bell(ch[lvl % 4] + 12), t, .32, 0, .6)
    m.write(path)


if __name__ == "__main__":
    import sys
    C.make(sys.modules[__name__])
