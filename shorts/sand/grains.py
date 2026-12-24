"""Coloured sand: a height field with grain noise, lit from the side."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from shorts.common.video import H, W

_r = np.random.default_rng(21)


def _n(s):
    x = gaussian_filter(_r.standard_normal((H, W)).astype(np.float32), s, mode="wrap")
    return x / x.std()


GRIT = (.75 * _n(.55) + .45 * _n(1.1)).astype(np.float32)
SPECK = _r.random((H, W)).astype(np.float32)
DUNE = _n(60).astype(np.float32)


@njit(cache=True, fastmath=True)
def light_sand(h, tint, pal, grit, speck, out, bump, flash):
    """h: height in pixels; tint: 0..1 position in the palette (rows of RGB)."""
    hh, ww = h.shape
    m = pal.shape[0] - 1
    for y in range(hh):
        y0, y1 = max(0, y - 1), min(hh - 1, y + 1)
        for x in range(ww):
            x0, x1 = max(0, x - 1), min(ww - 1, x + 1)
            gx = (h[y, x1] - h[y, x0]) * .5 + bump * (grit[y, x1] - grit[y, x0])
            gy = (h[y1, x] - h[y0, x]) * .5 + bump * (grit[y1, x] - grit[y0, x])
            # Light from the upper left, low over the surface.
            d = (.55 * gx + .60 * gy + .62) / (1 + gx * gx + gy * gy) ** .5
            lit = .20 + 1.18 * max(0.0, d)
            p = min(max(tint[y, x] + .018 * grit[y, x], 0), .9999) * m
            i = int(p)
            f = p - i
            sp = 1.0
            if speck[y, x] > .97:
                sp = 1.45
            elif speck[y, x] < .05:
                sp = .60
            for c in range(3):
                v = (pal[i, c] * (1 - f) + pal[i + 1, c] * f) * lit * sp * flash
                out[y, x, c] = np.uint8(min(255.0, v))
