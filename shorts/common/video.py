"""Frame writer, final assembly and measurement."""
import json
import re
import subprocess
from pathlib import Path

W, H, FPS = 1080, 1920, 60
ROOT = Path(__file__).resolve().parents[2]


def out_dir(name):
    d = ROOT / "build" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


class Writer:
    """Pipes raw RGB frames to H.264."""

    def __init__(self, path, size=(W, H), fps=FPS, crf=18):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv",
             "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-maxrate", "26M", "-bufsize", "52M", "-pix_fmt", "yuv420p",
             "-threads", "2", "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", str(path)], stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("ffmpeg failed")


def loudness(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af",
                        "loudnorm=I=-14:TP=-1:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True, check=True).stderr
    return json.loads(re.search(r"\{[^{}]*\}\s*$", r).group(0))


def mux(video, wav, out):
    """Join picture and sound at about -14 LUFS (one linear gain, then a peak limiter)."""
    gain = -14 - float(loudness(wav)["input_i"])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
                    "-c:v", "copy", "-af", f"volume={gain:.2f}dB,alimiter=limit=0.66:attack=2:release=40:level=disabled",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart",
                    "-shortest", str(out)], check=True)
