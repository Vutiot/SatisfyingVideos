"""Fast chalk marks on black: grains, strokes and rings, lit additively by the brightest mark."""
import cv2
import numpy as np
from numba import njit

from shorts.common import synth as S
from shorts.common.hud import BLACK, GOLD, IVORY, hud
from shorts.common.video import FPS, H, W, Writer, mux, out_dir

IV, GO = np.array(IVORY, np.float32), np.array(GOLD, np.float32) * 1.06
CX, CY = W / 2, 862.0
TOP, BOT = 330, 1404                      # rows that hold the geometry
_r = np.random.default_rng(9)
_n = _r.random((H, W)).astype(np.float32)
_c = cv2.GaussianBlur(_r.random((H, W)).astype(np.float32), (0, 0), 1.6)
_c = (_c - _c.mean()) / _c.std()
TOOTH = np.clip(.86 + .17 * _c + .22 * (_n - .5), .38, 1.18)[..., None]      # paper tooth


def blank():
    return np.zeros((H, W, 3), np.float32)


def mix(k):
    """k = 0 ivory, 1 gold; returns (n, 3)."""
    k = np.clip(np.atleast_1d(np.asarray(k, np.float32)), 0, 1)[:, None]
    return IV * (1 - k) + GO * k


@njit(cache=True, fastmath=True)
def dots(img, x, y, r, col, a):
    """Soft-edged grains. All arguments are arrays of the same length."""
    h, w = img.shape[0], img.shape[1]
    for i in range(len(x)):
        if a[i] <= .004 or r[i] <= .05:
            continue
        R = r[i] + .7
        for v in range(max(0, int(y[i] - R)), min(h, int(y[i] + R) + 2)):
            for u in range(max(0, int(x[i] - R)), min(w, int(x[i] + R) + 2)):
                k = r[i] + .5 - np.sqrt((u - x[i]) ** 2 + (v - y[i]) ** 2)
                if k > 0:
                    k = min(k, 1.0) * a[i]
                    for c in range(3):
                        q = col[i, c] * k
                        if q > img[v, u, c]:
                            img[v, u, c] = q


@njit(cache=True, fastmath=True)
def lines(img, x0, y0, x1, y1, wd, col, a):
    """Round-ended strokes; wd is the half width."""
    h, w = img.shape[0], img.shape[1]
    for i in range(len(x0)):
        if a[i] <= .004:
            continue
        dx, dy = x1[i] - x0[i], y1[i] - y0[i]
        L2 = dx * dx + dy * dy + 1e-9
        R = wd[i] + 1
        xa, xb = min(x0[i], x1[i]) - R, max(x0[i], x1[i]) + R
        for v in range(max(0, int(min(y0[i], y1[i]) - R)), min(h, int(max(y0[i], y1[i]) + R) + 2)):
            ua, ub = xa, xb
            if abs(dy) > 2:                # only the columns the stroke crosses on this row
                xc = x0[i] + dx * (v - y0[i]) / dy
                e = R * np.sqrt(L2) / abs(dy) + 1
                ua, ub = max(xa, xc - e), min(xb, xc + e)
            for u in range(max(0, int(ua)), min(w, int(ub) + 2)):
                s = ((u - x0[i]) * dx + (v - y0[i]) * dy) / L2
                s = min(1.0, max(0.0, s))
                k = wd[i] + .5 - np.sqrt((u - x0[i] - s * dx) ** 2 + (v - y0[i] - s * dy) ** 2)
                if k > 0:
                    k = min(k, 1.0) * a[i]
                    for c in range(3):
                        q = col[i, c] * k
                        if q > img[v, u, c]:
                            img[v, u, c] = q


@njit(cache=True, fastmath=True)
def rings(img, x, y, r, wd, col, a, fill):
    """Circle outlines with a faint fill."""
    h, w = img.shape[0], img.shape[1]
    for i in range(len(x)):
        R = r[i] + wd[i] + 1
        for v in range(max(0, int(y[i] - R)), min(h, int(y[i] + R) + 2)):
            t = R * R - (v - y[i]) ** 2
            if t <= 0:
                continue
            e = np.sqrt(t)
            q = (r[i] - wd[i] - 1) ** 2 - (v - y[i]) ** 2
            inner = np.sqrt(q) if q > 0 and r[i] > wd[i] + 1 else 0.0
            for u in range(max(0, int(x[i] - e)), min(w, int(x[i] + e) + 2)):
                if abs(u - x[i]) < inner:
                    k = fill[i]
                else:
                    d = np.sqrt((u - x[i]) ** 2 + (v - y[i]) ** 2)
                    k = max(min(1.0, wd[i] + .5 - abs(d - r[i])) * a[i], fill[i] if d < r[i] else 0.0)
                if k > 0:
                    for c in range(3):
                        z = col[i, c] * k
                        if z > img[v, u, c]:
                            img[v, u, c] = z


def finish(c, glow=.35):
    """Paper tooth, a small halo, black ground."""
    b = c[TOP:BOT] * TOOTH[TOP:BOT]
    if glow:
        s = cv2.resize(b, (W // 4, (BOT - TOP) // 4), interpolation=cv2.INTER_AREA)
        s = cv2.GaussianBlur(s, (0, 0), 5)
        b += glow * cv2.resize(s, (W, BOT - TOP), interpolation=cv2.INTER_LINEAR)
    out = np.empty((H, W, 3), np.uint8)
    out[:] = BLACK
    b += np.array(BLACK, np.float32)
    out[TOP:BOT] = np.minimum(b, 255)
    return out


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def film(mod, path, stills=None):
    """mod.frame(t) -> canvas; mod.labels(t) -> overlay text."""
    w = None if stills else Writer(path)
    for fr in range(int(round(mod.DUR * FPS))):
        if stills is not None and fr not in stills:
            continue
        t = fr / FPS
        shot = hud(finish(mod.frame(t)), *mod.labels(t))
        if stills is not None:
            yield fr, shot
        else:
            w.write(shot)
    if w:
        w.close()


def bed(m, dur, bar, chords, beat=None, soft=.3, pad=.45, bass=.5):
    """Held chords, a round bass and a soft low pulse under the notes the picture plays."""
    for i in range(int(round(dur / bar))):
        root, ch = chords[i % len(chords)]
        m.add(S.pad(ch[:3], bar), i * bar, pad, 0, .5)
        m.add(S.bass(root, bar * .8), i * bar, bass, 0, .05)
        for j in range(int(round(bar / beat)) if beat else 0):
            m.add(S.thud(54, 1.2), i * bar + j * beat, soft * (1 if j == 0 else .6), 0, .2)


def make(mod):
    d = out_dir(mod.NAME)
    mod.audio(d / "sound.wav")
    list(film(mod, d / "picture.mp4"))
    mux(d / "picture.mp4", d / "sound.wav", d / f"{mod.NAME}.mp4")
