"""Add the caption and the soundtrack to a rendered Blender video.

  python -m shorts.blender.finish rolling_polygons picture_raw.mp4
"""
import importlib
import subprocess
import sys

import numpy as np

from shorts.common.caption import caption
from shorts.common.video import FPS, H, W, Writer, mux, out_dir


def main(name, raw):
    mod = importlib.import_module(f"shorts.blender.{name}")
    d = out_dir(name)
    mod.audio(d / "sound.wav")
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", raw, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    w = Writer(d / "picture.mp4")
    n = 0
    while len(b := p.stdout.read(W * H * 3)) == W * H * 3:
        w.write(caption(np.frombuffer(b, np.uint8).reshape(H, W, 3).copy(), mod.CAPTION, n / FPS, (255, 248, 232)))
        n += 1
    w.close()
    if n != round(mod.DUR * FPS):
        raise SystemExit(f"{name}: expected {round(mod.DUR * FPS)} frames, got {n}")
    mux(d / "picture.mp4", d / "sound.wav", d / f"{name}.mp4")


if __name__ == "__main__":
    main(*sys.argv[1:3])
