"""Bell curve: coloured grains fall through 12 rows of pegs, one row per beat step.

At each peg a grain goes left or right with equal chance. Nobody arranges the
result, yet the piles always build the same bell. Clumps of mixed colours split
as they fall because each colour belongs to one pile.
"""
from math import comb

import cv2
import numpy as np
from numba import njit

from shorts.common import synth as S
from shorts.common.caption import caption
from shorts.common.video import FPS, H, W, Writer, mux, out_dir
from shorts.sand.grains import DUNE, GRIT, SPECK, light_sand

NAME = "bell_curve"
DUR, STEP = 30.0, .125
ROWS, DX, DY = 12, 78, 62
CX, TOP = W / 2, 372            # first peg
FLOOR = 1610
R = 8.8
PER_ROW = 5
CAPTION = "12 coin flips each. Watch the pile."
RELEASE = 20.0                  # seconds of pouring
DRAIN = 25.0
NCOL = 13
COLS = np.array([(255, 84, 112), (255, 98, 84), (255, 126, 62), (255, 164, 52), (255, 206, 74), (186, 222, 92),
                 (92, 214, 140), (54, 206, 190), (62, 176, 240), (104, 136, 250), (150, 112, 246), (198, 98, 232), (236, 92, 190)], np.float32)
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
    x = CX + (k - ROWS / 2) * DX + (c - (PER_ROW - 1) / 2) * 13.4 + (row % 2 - .5) * 5
    return x, FLOOR - 10 - row * 12.4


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
    y[pre] = TOP - 16 - 118 * (1 - tau ** 2)
    on = (u >= 0) & (u < ROWS)
    i = np.floor(u[on]).astype(int)
    f = u[on] - i
    idx = np.nonzero(on)[0]
    a = COL[idx, i] * 2 - i
    b = COL[idx, i + 1] * 2 - (i + 1)
    spread = np.minimum(1, (i + f) / 2 + .4)
    x[on] = CX + (a + (b - a) * f) * DX / 2 + JIT[on, 0] * 5.0 * spread
    y[on] = TOP - 16 + (i + f * f * 1.7 - .7 * f) * DY + JIT[on, 1] * 3.5
    fall = u >= ROWS
    tt = (u[fall] - ROWS) * STEP
    y0 = TOP - 16 + ROWS * DY + JIT[fall, 1] * 3.5
    v0 = 2.7 * DY / STEP
    land = (-v0 + np.sqrt(v0 ** 2 + 2 * G * (SY[fall] - y0))) / G
    yy = np.where(tt < land, y0 + v0 * tt + G / 2 * tt ** 2, SY[fall] - 9 * np.abs(np.sin((tt - land) * 38)) * np.exp(-(tt - land) / .05))
    p = np.clip(tt / land, 0, 1)
    x0 = CX + (FATE[fall] - ROWS / 2) * DX + JIT[fall, 0] * 5
    x[fall] = x0 + (SX[fall] - x0) * p
    y[fall] = yy
    if 22.9 <= t < DRAIN:                   # the piles hop as the curve passes, then all together
        for t0, amp in ((22.95 + .1 * FATE, 16), (24.25, 26)):
            q = t - t0
            hop = amp * np.sin(np.clip(q / .24, 0, 1) * np.pi)
            y = y - hop * (.35 + .65 * (SLOT // PER_ROW) / 35)
    if t >= DRAIN:                         # the floor opens from the middle outwards
        d = t - DRAIN - .05 * np.abs(FATE - 6) - .012 * (SLOT // PER_ROW) - .02 * RND
        y = np.where(d > 0, y + G / 2 * np.clip(d, 0, 2) ** 2, y)
    return x, y


def curve_y(x):
    s = (x - CX) / DX
    peak = 760 / np.sqrt(2 * np.pi * 3) / PER_ROW * 12.4
    return FLOOR - 26 - peak * np.exp(-s * s / 6)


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
    for b in range(15):
        root, ch = CHORDS[b % 4]
        t = b * bar
        m.add(S.pad(ch, bar), t, .3 + .02 * b, 0, .5)
        full = 1 <= b < 12 or b == 14
        for j in range(8):
            tt = t + j * bar / 8
            if full and (j in (0, 4) or (b >= 6 and j == 3)):
                m.add(S.kick(), tt, .85, 0, .05)
            if b >= 3 and full and j in (2, 6):
                m.add(S.snap(), tt, .4, 0, .15)
            if full and j in (0, 3, 6):
                m.add(S.bass(root, .4), tt, .7, 0, .03)
    # The curve lights up, then the floor opens.
    for i, n in enumerate([57, 60, 64, 67, 69, 72, 76, 72, 69, 67, 64, 60, 57]):
        m.add(S.bell(n + 12), 22.9 + i * .1, .4, i / 6 - 1, .6)
    for n in (57, 64, 69, 72, 76):
        m.add(S.bell(n), 24.25, .4, 0, .7)
    m.add(S.thud(50), 24.25, 1, 0, .3)
    m.add(S.thud(42, 1.6), DRAIN, 1.3, 0, .3)
    d = 2.0
    m.add(S.hiss(d, 500, 7000) * np.exp(-np.arange(int(d * S.SR)) / S.SR / .55), DRAIN, 2.4, 0, .3)
    for i in range(12):
        m.add(S.kalimba(81 - [0, 2, 5, 7, 9][i % 5] - 12 * (i // 5)), DRAIN + .1 * i, .4, .5 * (-1) ** i, .5)
    m.add(S.hiss(3.2, 2000, 9000) * np.linspace(.2, 1, int(3.2 * S.SR)), 26.6, .8, 0, .2)
    for i in range(24):
        m.add(S.kalimba(PENTA[i % 13] + 12), 26.75 + i * .125, .16 + .012 * i, .5 * (-1) ** i, .4)
    m.write(path)


@njit(cache=True, fastmath=True)
def blobs(img, x, y, fate, rnd, cols, r, dx, dy, shadow):
    hh, ww = img.shape[0], img.shape[1]
    for i in range(len(x)):
        if not (y[i] == y[i]) or y[i] > hh + 20 or y[i] < -20:
            continue
        rr = r * (.86 + .3 * rnd[i])
        cx, cy = x[i] + dx, y[i] + dy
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
                if shadow:
                    for c in range(3):
                        img[yy, xx, c] = np.uint8(img[yy, xx, c] * (1 - .5 * al))
                    continue
                nz = max(0.0, 1 - d * d) ** .5
                lit = .34 + .85 * max(0.0, -.5 * px - .55 * py + .62 * nz)
                h = (xx * 374761 + yy * 668265 + i * 1274126) & 1023
                lit *= .84 + .32 * h / 1023.0
                if h > 1000:
                    lit *= 1.5
                for c in range(3):
                    v = cols[fate[i], c] * lit * (.88 + .24 * rnd[i])
                    img[yy, xx, c] = np.uint8(min(255.0, img[yy, xx, c] * (1 - al) + v * al))


PAL = np.array([(74, 46, 92), (50, 34, 78), (30, 22, 54)], np.float32)


def board():
    """Dark sand bed with a routed funnel and pile dividers."""
    h = DUNE * 5 + 2.2 * np.sin((np.mgrid[0:H, 0:W][0] + 26 * DUNE) / 11)
    h = h.astype(np.float32)
    img = np.empty((H, W, 3), np.uint8)
    light_sand(h, np.clip(.45 + .1 * DUNE, 0, 1).astype(np.float32), PAL, GRIT, SPECK, img, .40, 1.0)
    for k in range(NCOL + 1):
        x = int(CX + (k - NCOL / 2) * DX)
        y0 = int(TOP + ROWS * DY + 8)
        cv2.line(img, (x + 5, y0 + 6), (x + 5, FLOOR), (18, 12, 32), 7, cv2.LINE_AA)
        cv2.line(img, (x, y0), (x, FLOOR), (196, 142, 92), 5, cv2.LINE_AA)
        cv2.line(img, (x - 1, y0), (x - 1, FLOOR), (240, 196, 140), 2, cv2.LINE_AA)
    return img


def funnel(img, level, t):
    """Reservoir at the top; its mixed sand sinks as it pours."""
    y1, y0 = TOP - 122, 96
    n = 260
    r = np.random.default_rng(3)
    v = r.random(n) ** .6
    yy = y1 - 8 - (y1 - y0 - 20) * (1 - v)
    half = 14 + (y1 - yy) * 1.55
    xx = CX + (r.random(n) * 2 - 1) * (half - 10)
    show = yy > y1 - (y1 - y0) * level
    jig = 1.2 * np.sin(t * 60 + np.arange(n)) if level > .02 else 0
    xs, ys = (xx + jig)[show].astype(np.float64), yy[show].astype(np.float64)
    o = np.argsort(ys)
    blobs(img, xs[o], ys[o], r.integers(1, 12, n)[show][o], r.random(n)[show][o], COLS, R + 1, 0., 0., False)
    for sg in (-1, 1):
        a = (int(CX + sg * 20), y1 + 8)
        b = (int(CX + sg * (24 + (y1 - y0) * 1.55)), y0)
        cv2.line(img, (a[0] + 6, a[1] + 8), (b[0] + 6, b[1] + 8), (18, 12, 32), 13, cv2.LINE_AA)
        cv2.line(img, a, b, (196, 142, 92), 11, cv2.LINE_AA)
        cv2.line(img, (a[0] - 2, a[1] - 3), (b[0] - 2, b[1] - 3), (244, 200, 146), 3, cv2.LINE_AA)


def video(path, stills=None):
    w = None if stills else Writer(path)
    base = board()
    for fr in range(int(round(DUR * FPS))):
        if stills is not None and fr not in stills:
            continue
        t = fr / FPS
        img = base.copy()
        s = t / STEP
        lit = {}
        # A peg hit in the last few steps still glows.
        for back in range(4):
            q = int(s) - back
            i = q - REL
            g = np.nonzero((i >= 0) & (i < ROWS))[0]
            e = np.exp(-(s - q) / 1.1)
            for a, rr in zip(g, i[g]):
                key = (rr, COL[a, rr] * 2 - rr)
                if e > lit.get(key, (0, 0))[0]:
                    lit[key] = (e, FATE[a])
        for r_ in range(ROWS):
            for c in range(r_ + 1):
                side = c * 2 - r_
                x, y = CX + side * DX / 2, TOP + r_ * DY
                e, k = lit.get((r_, side), (0, 0))
                p = (int(x * 8), int((y + 5 * e) * 8))
                cv2.circle(img, (p[0] + 40, p[1] + 48), int((9 + 3 * e) * 8), (18, 12, 32), -1, cv2.LINE_AA, 3)
                col = np.array([214, 160, 104]) * (1 - e) + (COLS[k] * .6 + 102) * e
                cv2.circle(img, p, int((8.5 + 5 * e) * 8), tuple(map(int, col)), -1, cv2.LINE_AA, 3)
                cv2.circle(img, (p[0] - 20, p[1] - 22), int(2.6 * 8), (255, 236, 206), -1, cv2.LINE_AA, 3)
        x, y = positions(t)
        ok = np.isfinite(y)
        xx, yy, ff, rr_ = x[ok], y[ok], FATE[ok], RND[ok]
        blobs(img, xx, yy, ff, rr_, COLS, R, 5., 6., True)
        blobs(img, xx, yy, ff, rr_, COLS, R, 0., 0., False)
        level = 1 - np.searchsorted(REL, s + 2) / len(REL)
        if t > 26.6:
            level = min(1, (t - 26.6) / 3.0)
            q = np.random.default_rng(fr)
            blobs(img, CX + q.normal(0, 26, 40), q.uniform(-10, 150, 40), q.integers(1, 12, 40), q.random(40), COLS, R, 0., 0., False)
        funnel(img, level, t)
        if t < DRAIN or t > DRAIN + 2:
            cv2.rectangle(img, (int(CX - 6.6 * DX), FLOOR), (int(CX + 6.6 * DX), FLOOR + 16), (196, 142, 92), -1)
            cv2.rectangle(img, (int(CX - 6.6 * DX), FLOOR), (int(CX + 6.6 * DX), FLOOR + 4), (244, 200, 146), -1)
        if 22.9 <= t < DRAIN:
            a = min(1, (t - 22.9) / 1.3)
            cx = np.linspace(CX - 6.4 * DX, CX - 6.4 * DX + 12.8 * DX * a, 160)
            pts = (np.stack([cx, curve_y(cx)], 1) * 8).astype(np.int32)
            pulse = np.exp(-max(0, t - 24.25) / .2) if t >= 24.25 else 0
            glow = np.zeros((H // 4, W // 4, 3), np.uint8)
            cv2.polylines(glow, [pts // 4], False, (255, 236, 190), 5, cv2.LINE_AA, 3)
            glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 5), (W, H))
            img = cv2.addWeighted(img, 1, glow, .7 + .8 * pulse, 0)
            cv2.polylines(img, [pts], False, (255, 250, 236), int(9 + 8 * pulse), cv2.LINE_AA, 3)
        shot = caption(img, CAPTION, t, (255, 246, 226), y=1705)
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
