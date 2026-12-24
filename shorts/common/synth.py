"""Small additive/percussive synthesiser with a loop-safe mixer.

Everything is mixed into a circular buffer: tails that pass the end of the
video wrap round to its start, so the audio loops without a gap.
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000
_rng = np.random.default_rng(7)


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def _t(d):
    return np.arange(int(d * SR)) / SR


def _fade(x, a=0.002, r=0.01):
    n, m = max(1, int(a * SR)), max(1, int(r * SR))
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n)
    x[-m:] *= np.linspace(1, 0, m)
    return x


def band(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def noise(d):
    return _rng.standard_normal(int(d * SR))


def modal(f, partials, d):
    """Sum of decaying sines: partials = (ratio, gain, decay seconds)."""
    t = _t(d)
    x = sum(g * np.sin(2 * np.pi * f * r * t) * np.exp(-t / tau)
            for r, g, tau in partials if f * r < SR * 0.45)
    return _fade(x)


def marimba(n):
    f = midi(n)
    k = (220 / f) ** 0.4
    x = modal(f, [(1, 1, .42 * k), (3.93, .28, .11 * k), (9.6, .1, .04)], 1.6)
    c = band(noise(.02), 800, 5000) * np.exp(-_t(.02) / .004) * .25
    x[:len(c)] += c
    return x * .7


def kalimba(n):
    f = midi(n)
    x = modal(f, [(1, 1, .8), (2.0, .12, .4), (5.4, .22, .12), (8.9, .08, .05)], 2.4)
    c = band(noise(.012), 1500, 7000) * np.exp(-_t(.012) / .003) * .2
    x[:len(c)] += c
    return x * .6


def pluck(n, bright=.5, d=1.8):
    """Harp-like string."""
    f = midi(n)
    parts = [(k, (bright ** (k - 1)) / k ** .3, 1.1 / (1 + .5 * (k - 1)) * (220 / f) ** .3)
             for k in range(1, 9)]
    return modal(f, parts, d) * .5


def bell(n):
    return modal(midi(n), [(1, 1, 1.4), (2.76, .5, .8), (5.4, .25, .35), (8.93, .12, .18)], 3) * .4


def bass(n, d=.6):
    t = _t(d)
    f = midi(n)
    x = np.sin(2 * np.pi * f * t) + .35 * np.sin(4 * np.pi * f * t) + .12 * np.sin(6 * np.pi * f * t)
    return _fade(np.tanh(1.3 * x) * np.exp(-t / (d * .55)), .005, .04) * .6


def thud(f=70, weight=1.0):
    """Heavy block landing on a wooden key."""
    t = _t(.5)
    ph = 2 * np.pi * np.cumsum(f * (1 + 1.6 * np.exp(-t / .018))) / SR
    x = np.sin(ph) * np.exp(-t / (.10 * weight + .03))
    k = band(noise(.06), 250, 2200) * np.exp(-_t(.06) / .010) * .35
    x[:len(k)] += k
    return _fade(x, .001) * .9


def kick():
    return thud(48, 1.2)


def wood(f=900):
    return modal(f, [(1, 1, .035), (2.57, .5, .018), (4.2, .25, .01)], .2) * .6


def shaker(d=.07):
    return _fade(band(noise(d), 5000, 12000) * np.exp(-_t(d) / (d * .35)), .004) * .25


def snap():
    x = band(noise(.16), 1200, 6500) * np.exp(-_t(.16) / .035)
    return _fade(x) * .45


def hiss(d, lo=1500, hi=7000):
    return _fade(band(noise(d), lo, hi), .02, .05) * .2


def pad(notes, d):
    """Warm held chord, slow attack, soft top."""
    t = _t(d + 1.0)
    x = np.zeros((len(t), 2))
    for i, n in enumerate(notes):
        for ch, det in ((0, -.0016), (1, .0016)):
            f = midi(n) * (1 + det)
            for k, g in ((1, 1), (2, .32), (3, .14), (4, .05)):
                x[:, ch] += g * np.sin(2 * np.pi * f * k * t + i * 1.7 + k + ch * .8)
    env = np.minimum(1, t / .35) * np.clip((d + 1.0 - t) / 1.0, 0, 1)
    return x * (env * (1 + .15 * np.sin(2 * np.pi * .7 * t)))[:, None] / len(notes) * .35


class Mix:
    def __init__(self, seconds):
        self.n = int(round(seconds * SR))
        self.dry = np.zeros((self.n, 2))
        self.wet = np.zeros((self.n, 2))

    def add(self, x, t, gain=1.0, pan=0.0, send=.2):
        """pan in [-1, 1]; send = share going to the reverb."""
        x = np.asarray(x)
        if x.ndim == 1:
            a = (pan + 1) * np.pi / 4
            x = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2
        i = int(round(t * SR)) % self.n
        x = x[: self.n] * gain
        idx = slice(i, i + len(x))
        first = x[: self.n - i]
        for buf, g in ((self.dry, 1.0), (self.wet, send)):
            buf[idx][: len(first)] += first * g
            if len(first) < len(x):
                buf[: len(x) - len(first)] += x[len(first):] * g

    def reverb(self, seconds=1.8):
        n = int(seconds * SR)
        t = np.arange(n) / SR
        ir = np.random.default_rng(3).standard_normal((n, 2)) * np.exp(-t / (seconds / 5))[:, None]
        ir = sosfilt(butter(1, [250, 5200], "band", fs=SR, output="sos"), ir, axis=0)
        ir[: int(.012 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum(0))
        full = np.zeros((self.n, 2))
        m = min(n, self.n)
        full[:m] = ir[:m]
        # A product of spectra is a circular convolution, hence a seamless loop.
        return np.fft.irfft(np.fft.rfft(self.wet, axis=0) * np.fft.rfft(full, axis=0), self.n, axis=0)

    def write(self, path, drive=1.0):
        x = self.dry + self.reverb()
        # Presence, so the notes carry on a phone speaker.
        x = x + .9 * sosfilt(butter(1, 2200, "high", fs=SR, output="sos"), x, axis=0)
        x = x / (np.sqrt((x ** 2).mean()) + 1e-9) * .16 * drive
        x = np.tanh(x * 1.05) / 1.05
        x *= .89 / max(.89, np.abs(x).max())
        wavfile.write(path, SR, (x * 32767).astype(np.int16))
