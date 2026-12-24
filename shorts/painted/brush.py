"""Dry gouache brush on rough paper.

A stroke is a ribbon of bristles. Each bristle has its own pigment load; it
deposits only where the load beats the paper's tooth, which gives broken edges
and streaks instead of smooth gradients. Relief is kept in a height map.
"""
import cv2
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from shorts.common.video import H, W

_r = np.random.default_rng(11)


def _noise(shape, sigma, rng=_r):
    x = gaussian_filter(rng.standard_normal(shape).astype(np.float32), (sigma[1], sigma[0]), mode="wrap")
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / (hi - lo), 0, 1)


def paper_grain():
    g = .55 * _noise((H, W), (1.3, 1.3)) + .3 * _noise((H, W), (3.5, 2.5)) + .15 * _noise((H, W), (.6, .6))
    return (np.clip((g - .2) / .6, 0, 1) * 255).astype(np.uint8)


def bristles():
    """Rows run across the brush, columns run along the stroke."""
    b = .65 * _noise((256, 2048), (70, 1.6)) + .35 * _noise((256, 2048), (9, 1.0))
    return (np.clip((b - .15) / .7, 0, 1) * 255).astype(np.uint8)


GRAIN, BRISTLE = paper_grain(), bristles()


@njit(cache=True, fastmath=True)
def _stroke(img, hgt, grain, br, pts, wid, col, s0, load, seed):
    s = s0
    hh, ww = grain.shape
    for i in range(len(pts) - 1):
        x0, y0, x1, y1 = pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1]
        dx, dy = x1 - x0, y1 - y0
        L = (dx * dx + dy * dy) ** .5
        if L < 1e-3:
            continue
        dx /= L
        dy /= L
        w = .5 * (wid[i] + wid[i + 1])
        ov = min(.35 * w, 4.0) + 1
        if w < .6:
            s += L
            continue
        for y in range(max(0, int(min(y0, y1) - w - ov)), min(hh, int(max(y0, y1) + w + ov) + 1)):
            for x in range(max(0, int(min(x0, x1) - w - ov)), min(ww, int(max(x0, x1) + w + ov) + 1)):
                px, py = x - x0, y - y0
                a = px * dx + py * dy
                if a < -ov or a > L + ov:
                    continue
                u = (py * dx - px * dy) / w
                if u < -1 or u > 1:
                    continue
                b = br[int((u * .5 + .5) * 250) & 255, (int((s + a) * 1.0) + seed * 389) & 2047]
                k = b * .62 + grain[y, x] * .38 + load - 150.0 * max(0.0, abs(u) - .72) / .28
                if k <= 96:
                    continue
                al = min(1.0, (k - 96) / 34.0)
                sh = .78 + .34 * b / 255.0
                for c in range(3):
                    v = col[c] * sh
                    img[y, x, c] = np.uint8(min(255.0, img[y, x, c] * (1 - al) + v * al))
                hgt[y, x] = np.uint8(hgt[y, x] * (1 - al) + (70 + b * .7) * al)
        s += L
    return s


def stroke(img, hgt, pts, width, col, s0=0.0, load=40.0, seed=0):
    """width: half-width in pixels (scalar or one per point). load > 0 is wetter."""
    pts = np.asarray(pts, np.float64)
    wid = np.broadcast_to(np.asarray(width, np.float64), (len(pts),)).copy()
    return _stroke(img, hgt, GRAIN, BRISTLE, pts, wid, np.asarray(col, np.float64), float(s0), float(load), int(seed))


@njit(cache=True, fastmath=True)
def _daub(img, hgt, grain, br, cx, cy, r, col, ang, load, seed):
    ca, sa = np.cos(ang), np.sin(ang)
    hh, ww = grain.shape
    for y in range(max(0, int(cy - r * 1.15)), min(hh, int(cy + r * 1.15) + 1)):
        for x in range(max(0, int(cx - r * 1.15)), min(ww, int(cx + r * 1.15) + 1)):
            px, py = x - cx, y - cy
            d = (px * px + py * py) ** .5 / r
            if d > 1.12:
                continue
            u = -px * sa + py * ca
            a = px * ca + py * sa + .25 * u * u / r
            b = br[int((u / r * .5 + .5) * 210 + 20) & 255, (int(a * .8) + seed * 531) & 2047]
            k = b * .6 + grain[y, x] * .4 + load - 900.0 * max(0.0, d - .93)
            if k <= 96:
                continue
            al = min(1.0, (k - 96) / 30.0)
            lit = .80 + .30 * b / 255.0 - .20 * (px * .5 + py * .85) / r
            for c in range(3):
                img[y, x, c] = np.uint8(max(0.0, min(255.0, img[y, x, c] * (1 - al) + col[c] * lit * al)))
            hgt[y, x] = np.uint8(hgt[y, x] * (1 - al) + (80 + b * .68) * al)


def daub(img, hgt, x, y, r, col, ang=.6, load=70.0, seed=0):
    """A round, visibly brushed blob."""
    if r >= 1:
        _daub(img, hgt, GRAIN, BRISTLE, float(x), float(y), float(r), np.asarray(col, np.float64),
              float(ang), float(load), int(seed))


def splatter(img, hgt, x, y, spread, n, col, rng, biggest=9):
    for _ in range(n):
        a, d = rng.uniform(0, 2 * np.pi), spread * rng.exponential(.5)
        daub(img, hgt, x + d * np.cos(a), y + d * np.sin(a), 1.2 + biggest * rng.random() ** 4,
             col, a, 90, int(rng.integers(99)))


def wash(col, load=85, step=92, seed=0):
    """Fill a sheet with broad horizontal strokes."""
    img = np.empty((H, W, 3), np.uint8)
    img[:] = np.asarray(col) * .9
    hgt = np.full((H, W), 90, np.uint8)
    for i, y in enumerate(range(-20, H + step, step)):
        xs = np.linspace(-60, W + 60, 30)
        ys = y + 10 * np.sin(xs / 190 + i * 2.1)
        stroke(img, hgt, np.stack([xs, ys], 1), step * .66, col, 997 * i, load, seed + i)
    return img, hgt


@njit(cache=True)
def fade(img, hgt, base, bh, k):
    """Pull the paint back toward the bare paper."""
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            for c in range(3):
                d = np.int64(base[y, x, c]) - np.int64(img[y, x, c])
                if d:
                    s = int(d * k)
                    img[y, x, c] = np.uint8(np.int64(img[y, x, c]) + (s if s else (1 if d > 0 else -1)))
            d = np.int64(bh[y, x]) - np.int64(hgt[y, x])
            hgt[y, x] = np.uint8(np.int64(hgt[y, x]) + int(d * k))


def night(col=(6, 9, 13)):
    """Bare black paper: only its tooth shows."""
    img = np.empty((H, W, 3), np.uint8)
    img[:] = col
    return img, np.full((H, W), 90, np.uint8)


def _boil_fields(n=5):
    r = np.random.default_rng(5)
    out = []
    for _ in range(n):
        f = np.stack([(_noise((H // 4, W // 4), (9, 9), r) - .5) * 5 for _ in range(2)], -1)
        out.append(np.round(cv2.resize(f, (W, H))).astype(np.int8))
    return out


BOIL = _boil_fields()


@njit(cache=True, fastmath=True)
def _finish(img, hgt, grain, bo, out, flash):
    hh, ww = grain.shape
    for y in range(hh):
        for x in range(ww):
            sx = min(ww - 2, max(1, x + bo[y, x, 0]))
            sy = min(hh - 2, max(1, y + bo[y, x, 1]))
            rel = (np.int64(hgt[sy, sx]) - np.int64(hgt[sy - 1, sx - 1])) * .0046 + (np.int64(grain[y, x]) - 128) * .0008
            k = (1.14 + max(-.3, min(.3, rel))) * flash
            for c in range(3):
                out[y, x, c] = np.uint8(min(255.0, img[sy, sx, c] * k))


def finish(img, hgt, frame, flash=1.0):
    """Light the relief and let the paint 'boil' at 12 frames per second."""
    out = np.empty_like(img)
    _finish(img, hgt, GRAIN, BOIL[(frame // 5) % len(BOIL)], out, float(flash))
    return out
