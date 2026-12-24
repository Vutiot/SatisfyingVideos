"""The shared minimalist look: near-black ground, ivory, one gold accent, quiet type."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shorts.common.video import H, W

BLACK = (6, 9, 13)
IVORY = (240, 233, 218)
GOLD = (232, 182, 92)
DIM = (120, 122, 126)
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"


@lru_cache(4096)
def _text(s, size, weight, color, spacing):
    f = ImageFont.truetype(FONT.format(weight), size)
    widths = [f.getlength(c) + spacing for c in s] if spacing else None
    w = int(sum(widths) if spacing else f.getlength(s)) + 8
    im = Image.new("L", (w, int(size * 1.5)), 0)
    d = ImageDraw.Draw(im)
    if spacing:
        x = 4
        for c, a in zip(s, widths):
            d.text((x, size * .75), c, font=f, fill=255, anchor="lm")
            x += a
    else:
        d.text((4, size * .75), s, font=f, fill=255, anchor="lm")
    return np.asarray(im, np.float32)[..., None] / 255, np.asarray(color, np.float32)


def text(img, s, y, size, weight="SemiBold", color=IVORY, spacing=0, alpha=1.0, x=W / 2):
    """Centred on (x, y)."""
    m, c = _text(s, size, weight, color, spacing)
    h, w = m.shape[:2]
    x0, y0 = int(x - w / 2), int(y - h / 2)
    a = max(0, -x0)
    b = min(w, W - x0)
    p = img[y0:y0 + h, x0 + a:x0 + b]
    k = m[:, a:b] * alpha
    p[:] = (p * (1 - k) + c * k).astype(np.uint8)


def hud(img, title, accent, label, value, progress):
    """Two title lines on top; one small label, one number and a hairline of progress below."""
    text(img, title, 212, 64)
    text(img, accent, 292, 64, color=GOLD)
    text(img, label, 1432, 25, "Medium", DIM, spacing=7)
    text(img, value, 1500, 78, "Medium")
    x0, x1, y = W // 2 - 150, W // 2 + 150, 1572
    cv2.rectangle(img, (x0, y), (x1, y + 2), (44, 47, 52), -1)
    cv2.rectangle(img, (x0, y), (int(x0 + 300 * min(1, max(0, progress))), y + 2), GOLD, -1)
    return img
