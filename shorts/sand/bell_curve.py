"""Bell curve: grains of sand fall through 12 rows of pegs, one row per beat step.

At each peg a grain goes left or right with equal chance. Nobody arranges the
result, yet the piles always build the same bell.
"""
from math import comb

import cv2
import numpy as np
from numba import njit

from shorts.common import synth as S
from shorts.common.hud import BLACK, GOLD, IVORY, hud
from shorts.common.video import FPS, H, W, Writer, mux, out_dir

NAME = "bell_curve"
DUR, STEP = 28.0, .125
ROWS, DX, DY = 12, 64, 43
CX, TOP = W / 2, 430            # first peg
FLOOR = 1372
R = 5.4
PER_ROW = 6
RELEASE = 20.0                  # seconds of pouring
DRAIN = 25.0
NCOL = 13
SWEEP = 22.0                              # the gold curve starts to draw
RISE = .1875                              # pace of the closing wave of pegs
WAVE = DUR - ROWS * RISE
PENTA = [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 76]
CHORDS = [(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 59, 62])]


def grains():
    """Release step, left/right choices and pile slot of every grain."""
    r = np.random.default_rng(12)
    want = [round(760 * comb(ROWS, k) / 2 ** ROWS) for k in range(NCOL)]
    fate = np.repeat(np.arange(NCOL), want)
    r.shuffle(fate)
    n = len(fate)
    steps = int(RELEASE / STEP)
    # Pour rate grows steadily: single notes first, a stream at the end.
    rate = .55 + 7.0 * (np.arange(steps) / steps) ** 1.5
    cum = np.cumsum(rate) / rate.sum() * n
    rel = np.searchsorted(cum, np.arange(n) + .5)
    rel -= rel[0]
    turns = np.zeros((n, ROWS), int)
    for i, k in enumerate(fate):
        turns[i, r.permutation(ROWS)[:k]] = 1
    slot = np.zeros(n, int)
    seen = np.zeros(NCOL, int)
    for i in np.argsort(rel, kind="stable"):
        slot[i] = seen[fate[i]]
        seen[fate[i]] += 1
    return rel, turns, fate, slot, r.normal(0, 1, (n, 2)), r.random(n)


REL, TURNS, FATE, SLOT, JIT, RND = grains()
COL = np.concatenate([np.zeros((len(REL), 1), int), np.cumsum(TURNS, 1)], 1)   # rights so far


def slot_xy(k, s):
    row, c = s // PER_ROW, s % PER_ROW
    x = CX + (k - ROWS / 2) * DX + (c - (PER_ROW - 1) / 2) * 9.8 + (row % 2 - .5) * 4
    return x, FLOOR - 7 - row * 9.3


SX, SY = slot_xy(FATE, SLOT)
G = 5200.0


def positions(t):
    """Where every grain is at time t; hidden ones are NaN."""
    n = len(REL)
    if t > DUR - 2 * STEP:                 # the next loop's first grains are already falling
        t -= DUR
    u = t / STEP - REL                     # steps since reaching peg row 0
    x, y = np.full(n, np.nan), np.full(n, np.nan)
    pre = (u >= -2) & (u < 0)
    tau = (u[pre] + 2) / 2
    x[pre] = CX + JIT[pre, 0] * 4
    y[pre] = TOP - 10 - 48 * (1 - tau ** 2)
    on = (u >= 0) & (u < ROWS)
    i = np.floor(u[on]).astype(int)
    f = u[on] - i
    idx = np.nonzero(on)[0]
    a = COL[idx, i] * 2 - i
    b = COL[idx, i + 1] * 2 - (i + 1)
    spread = np.minimum(1, (i + f) / 2 + .4)
    x[on] = CX + (a + (b - a) * f) * DX / 2 + JIT[on, 0] * 5.0 * spread
    y[on] = TOP - 10 + (i + f * f * 1.7 - .7 * f) * DY + JIT[on, 1] * 3.5
    fall = u >= ROWS
    tt = (u[fall] - ROWS) * STEP
    y0 = TOP - 10 + ROWS * DY + JIT[fall, 1] * 3.5
    v0 = 2.7 * DY / STEP
    land = (-v0 + np.sqrt(v0 ** 2 + 2 * G * (SY[fall] - y0))) / G
    yy = np.where(tt < land, y0 + v0 * tt + G / 2 * tt ** 2, SY[fall] - 9 * np.abs(np.sin((tt - land) * 38)) * np.exp(-(tt - land) / .05))
    p = np.clip(tt / land, 0, 1)
    x0 = CX + (FATE[fall] - ROWS / 2) * DX + JIT[fall, 0] * 5
    x[fall] = x0 + (SX[fall] - x0) * p
    y[fall] = yy
    if SWEEP <= t < DRAIN:                   # the piles hop as the curve passes, then all together
        for t0, amp in ((SWEEP + .05 + .16 * FATE, 9), (24.25, 16)):
            q = t - t0
            hop = amp * np.sin(np.clip(q / .24, 0, 1) * np.pi)
            y = y - hop * (.35 + .65 * (SLOT // PER_ROW) / 35)
    if t >= DRAIN:                         # the floor opens from the middle outwards
        d = t - DRAIN - .05 * np.abs(FATE - 6) - .012 * (SLOT // PER_ROW) - .02 * RND
        y = np.where(d > 0, y + G / 2 * np.clip(d, 0, 2) ** 2, y)
    return x, y


def curve_y(x):
    s = (x - CX) / DX
    peak = 760 / np.sqrt(2 * np.pi * 3) / PER_ROW * 9.3
    return FLOOR - 16 - peak * np.exp(-s * s / 6)


def audio(path):
    m = S.Mix(DUR)
    steps = int(DUR / STEP)
    for s in range(steps):
        t = s * STEP
        i = s - REL
        live = np.nonzero((i >= 0) & (i < ROWS))[0]
        row = i[live]
        # Only real peg hits sound; when many land at once the busiest pegs win.
        hits = {}
        for g, rr in zip(live, row):
            hits[(rr, COL[g, rr] * 2 - rr)] = hits.get((rr, COL[g, rr] * 2 - rr), 0) + 1
        best = sorted(hits.items(), key=lambda kv: (-int(kv[0][0] % 4 == s % 4), -kv[1], kv[0]))[:3]
        for q, ((rr, side), c) in enumerate(best):
            n = PENTA[int(np.clip(6 + side / 2 + rr / 12, 0, 12))] + 12
            m.add([S.marimba, S.kalimba, S.kalimba][q](n), t, (.62, .4, .28)[q] * (1.0 if s % 4 == 0 else .75), side / 9, .35)
        landed = int(((s - REL) == ROWS + 2).sum())
        if landed:
            m.add(S.shaker(.05), t, min(1.0, .25 + .12 * landed), .2, .1)
    bar = 2.0
    for b in range(14):
        root, ch = CHORDS[b % 4]
        t = b * bar
        m.add(S.pad(ch, bar), t, .3 + .02 * b, 0, .5)
        m.add(S.bass(root, 1.6), t, .5, 0, .05)
        if 1 <= b < 12:
            m.add(S.bass(root + 7, .8), t + 1.25, .3, 0, .05)
    # The curve lights up, then the floor opens.
    for i, n in enumerate([57, 60, 64, 67, 69, 72, 76, 72, 69, 67, 64, 60, 57]):
        m.add(S.bell(n + 12), SWEEP + .05 + i * .16, .4, i / 6 - 1, .6)
    for n in (57, 64, 69, 72, 76):
        m.add(S.bell(n), 24.25, .4, 0, .7)
    m.add(S.thud(50), 24.25, 1, 0, .3)
    m.add(S.thud(42, 1.6), DRAIN, .9, 0, .4)
    d = 2.0
    m.add(S.hiss(d, 500, 7000) * np.exp(-np.arange(int(d * S.SR)) / S.SR / .55), DRAIN, 1.0, 0, .3)
    for i in range(12):
        m.add(S.kalimba(81 - [0, 2, 5, 7, 9][i % 5] - 12 * (i // 5)), DRAIN + .1 * i, .4, .5 * (-1) ** i, .5)
    # The pegs light up from the bottom row to the top and hand over to the first grain.
    for i in range(ROWS):
        m.add(S.kalimba(PENTA[i] + 12), WAVE + i * RISE, .3 + .02 * i, i / 6 - 1, .5)
    m.write(path)


@njit(cache=True, fastmath=True)
def blobs(img, x, y, heat, rnd, cold, hot, r):
    hh, ww = img.shape[0], img.shape[1]
    for i in range(len(x)):
        if not (y[i] == y[i]) or y[i] > hh + 20 or y[i] < -20:
            continue
        rr = r * (.86 + .3 * rnd[i])
        cx, cy = x[i], y[i]
        ang = rnd[i] * 6.28
        for yy in range(max(0, int(cy - rr - 2)), min(hh, int(cy + rr + 3))):
            for xx in range(max(0, int(cx - rr - 2)), min(ww, int(cx + rr + 3))):
                px, py = (xx - cx) / rr, (yy - cy) / rr
                th = np.arctan2(py, px) + ang
                edge = 1 + .09 * np.cos(3 * th) + .06 * np.cos(5 * th + 1)      # rough grain outline
                d = (px * px + py * py) ** .5 / edge
                al = min(1.0, max(0.0, (1 - d) * rr + .5))
                if al <= 0:
                    continue
                nz = max(0.0, 1 - d * d) ** .5
                lit = .42 + .85 * max(0.0, -.5 * px - .55 * py + .62 * nz)
                h = (xx * 374761 + yy * 668265 + i * 1274126) & 1023
                lit *= .84 + .32 * h / 1023.0
                if h > 1000:
                    lit *= 1.5
                for c in range(3):
                    v = (cold[c] * (1 - heat[i]) + hot[c] * heat[i]) * lit * (.88 + .24 * rnd[i])
                    img[yy, xx, c] = np.uint8(min(255.0, img[yy, xx, c] * (1 - al) + v * al))


def video(path, stills=None):
    w = None if stills else Writer(path)
    base = np.empty((H, W, 3), np.uint8)
    base[:] = BLACK
    for k in range(NCOL + 1):
        x = int(CX + (k - NCOL / 2) * DX)
        cv2.line(base, (x, int(TOP + ROWS * DY + 60)), (x, FLOOR), (30, 33, 38), 2)
    cv2.line(base, (int(CX - 6.5 * DX), FLOOR), (int(CX + 6.5 * DX), FLOOR), (112, 90, 52), 2)
    ivory, gold = np.array(IVORY, float), np.array(GOLD, float) * 1.05
    for fr in range(int(round(DUR * FPS))):
        if stills is not None and fr not in stills:
            continue
        t = fr / FPS
        img = base.copy()
        s = t / STEP
        lit = {}
        for back in range(4):              # a peg hit in the last few steps still glows
            i = int(s) - back - REL
            g = np.nonzero((i >= 0) & (i < ROWS))[0]
            for a, rr in zip(g, i[g]):
                key = (rr, COL[a, rr] * 2 - rr)
                lit[key] = max(lit.get(key, 0), np.exp(-(s - int(s) + back) / 1.1))
        for r_ in range(ROWS):
            up = t - WAVE - (ROWS - 1 - r_) * RISE
            for c in range(r_ + 1):
                side = c * 2 - r_
                e = max(lit.get((r_, side), 0), np.exp(-up / .22) if up >= 0 else 0)
                col = np.array([92, 90, 86]) * (1 - e) + gold * e
                cv2.circle(img, (int((CX + side * DX / 2) * 8), int((TOP + r_ * DY + 3 * e) * 8)), int((3.4 + 3.2 * e) * 8),
                           tuple(int(min(255, v)) for v in col), -1, cv2.LINE_AA, 3)
        x, y = positions(t)
        ok = np.isfinite(y) & ~(y > FLOOR + 34)      # drained grains drop out of sight above the counter
        since = np.clip((t if t <= DUR - 2 * STEP else t - DUR) - (REL + ROWS) * STEP - .15, 0, 9)
        heat = np.exp(-since / .35)        # gold while it falls, ivory once it rests
        if t >= DRAIN:
            heat = np.maximum(heat, min(1, (t - DRAIN) / .3))
        blobs(img, x[ok], y[ok], heat[ok], RND[ok], ivory, gold, R)
        if SWEEP <= t < DRAIN + .3:
            cx = np.linspace(CX - 6.4 * DX, CX - 6.4 * DX + 12.8 * DX * min(1, (t - SWEEP) / 2.1), 160)
            pts = (np.stack([cx, curve_y(cx)], 1) * 8).astype(np.int32)
            pulse = np.exp(-(t - 24.25) / .2) if t >= 24.25 else 0
            over = img.copy()
            cv2.polylines(over, [pts], False, GOLD, int(3 + 4 * pulse), cv2.LINE_AA, 3)
            k = 1 - max(0, t - DRAIN) / .3
            img = cv2.addWeighted(over, k, img, 1 - k, 0)
        n = int((REL + ROWS + 1.2 < s).sum()) if t < DRAIN else int((y[ok] < FLOOR).sum())
        shot = hud(img, "Every fall is random.", "The shape never is.", "GRAINS", str(n), t / DUR)
        if stills is not None:
            yield fr, shot
        else:
            w.write(shot)
    if w:
        w.close()


def main():
    d = out_dir(NAME)
    audio(d / "sound.wav")
    list(video(d / "picture.mp4"))
    mux(d / "picture.mp4", d / "sound.wav", d / f"{NAME}.mp4")


if __name__ == "__main__":
    main()
