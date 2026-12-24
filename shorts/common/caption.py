"""One short line of text during the first seconds."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shorts.common.video import H, W

FONTS = ["/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
         "/usr/share/fonts/truetype/lato/Lato-Black.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
Y = 215


@lru_cache
def _mask(text):
    for f in FONTS:
        try:
            font = next(ImageFont.truetype(f, s) for s in range(74, 30, -2)
                        if ImageFont.truetype(f, s).getlength(text) < W - 150)
            break
        except OSError:
            continue
    im = Image.new("L", (W, 130), 0)
    ImageDraw.Draw(im).text((W / 2, 65), text, font=font, fill=255, anchor="mm")
    return np.asarray(im)


def caption(frame, text, t, color=(255, 255, 255), start=.25, end=3.2, y=Y):
    """Pops in just after the first beat and leaves before the build-up."""
    if not start <= t < end:
        return frame
    a = min(1, (t - start) / .12, (end - t) / .25)
    grow = 1 + .25 * np.exp(-(t - start) / .06)
    m = cv2.warpAffine(_mask(text), cv2.getRotationMatrix2D((W / 2, 65), 0, grow), (W, 130))
    m = (m.astype(np.float32) * a / 255)[..., None]
    y -= 65
    band = frame[y:y + 130]
    shadow = cv2.GaussianBlur(m, (0, 0), 7)[..., None] * .45
    band = band * (1 - shadow * (sum(color) > 380)) * (1 - m) + np.asarray(color, np.float32) * m
    frame[y:y + 130] = np.clip(band, 0, 255).astype(np.uint8)
    return frame
