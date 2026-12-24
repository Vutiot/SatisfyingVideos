"""Chaos to sync: twelve metronomes on one hanging board fall into step.

Each metronome pushes the board a little and the board pushes back on all of
them (the Kuramoto model of coupled oscillators). Every tick has its own note,
so scattered notes gather into one chord. A knock on the board scatters them
again, back to exactly where the video began.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

NAME = "chaos_to_sync"
DUR = 32.0
F = 1.0                 # swings per second once locked: 2 ticks per second = 120 bpm
N = 12
KNOCK = 28.0
CAPTION = "12 metronomes. Nobody conducts."
CHORDS = [(45, [57, 60, 64]), (41, [57, 60, 65]), (48, [55, 60, 64]), (43, [55, 59, 62])]
RATE = 960              # integration steps per second


def simulate():
    """Phase of every metronome minus the common beat; tick = phase crosses 0 or pi."""
    r = np.random.default_rng(17)
    n = int(DUR * RATE)
    # Evenly spread and shuffled: no beat at all at the start.
    th0 = 2 * np.pi * (r.permutation(N) + .5 * r.random(N)) / N
    own = r.normal(0, .55, N)
    own -= own.mean()
    out = np.empty((n + 1, N))
    th = th0.copy()
    k_end = int(KNOCK * RATE)
    for i in range(k_end + 1):
        out[i] = th
        t = i / RATE
        k = 1.15 * min(1, (t / 9) ** 1.4)
        drift = own * max(0, 1 - t / 17)          # escapements settle on the shared beat
        z = np.exp(1j * th).mean()
        th = th + (drift + k * abs(z) * np.sin(np.angle(z) - th)) / RATE
    # Put the shared beat on the grid, then make the last trace of spread vanish.
    lock = np.angle(np.exp(1j * out[k_end]).mean())
    out[: k_end + 1] -= lock
    th0 = th0 - lock
    goal = np.round((out[k_end]) / (2 * np.pi)) * 2 * np.pi
    t = np.arange(k_end + 1) / RATE
    w = np.clip((t - 14) / 4, 0, 1) ** 2 * (3 - 2 * np.clip((t - 14) / 4, 0, 1))
    out[: k_end + 1] += (goal - out[: k_end + 1]) * w[:, None]
    # After the knock each phase slides, by the shorter way, to its starting value.
    end = goal + (th0 - goal + np.pi) % (2 * np.pi) - np.pi
    u = np.clip(np.arange(n - k_end) / RATE / (DUR - KNOCK - .4), 0, 1)
    out[k_end + 1:] = goal + (end - goal) * (1 - (1 - u) ** 2.2)[:, None]
    return out, th0


PHASE, START = simulate()


def phase(t):
    """Total phase of all metronomes at time t."""
    t = t % DUR
    i = t * RATE
    a = int(i)
    f = i - a
    return PHASE[a] * (1 - f) + PHASE[min(a + 1, len(PHASE) - 1)] * f + 2 * np.pi * F * t


def order(t):
    return abs(np.exp(1j * phase(t)).mean())


def events():
    """(time, metronome, side): each pass through the middle ticks."""
    n = int(DUR * RATE)
    full = PHASE + 2 * np.pi * F * np.arange(n + 1)[:, None] / RATE
    ev = []
    for m in range(N):
        h = np.floor(full[:, m] / np.pi + 1e-9)
        for i in np.nonzero(np.diff(h) > 0)[0]:
            ev.append(((i + 1) / RATE, m, int(h[i + 1]) % 2))
    return sorted(ev)


EV = events()


def audio(path):
    from shorts.common import synth as S
    mx = S.Mix(DUR)
    for t, m, side in EV:
        o = order(min(t, DUR - .01))
        root, ch = CHORDS[int(t / 2 + 1e-3) % 4]
        voice = sorted(ch + [c + 12 for c in ch] + [c + 24 for c in ch] + [root + 12, root + 24, ch[0] + 36])[m]
        col = m % 3 - 1
        mx.add(S.wood(700 + 55 * m), t, .34 if side else .26, col * .6, .15)
        mx.add(S.kalimba(voice) if m % 2 else S.marimba(voice), t, (.42 if side else .30) * (1 - .35 * o), col * .6, .4)
    for b in range(16):
        t = b * 2.0
        root, ch = CHORDS[b % 4]
        locked = 7 <= b < 14
        mx.add(S.pad(ch, 2.0), t, .30 + .30 * locked, 0, .5)
        if 3 <= b < 14:
            mx.add(S.bass(root, 1.2), t, .55 + .2 * locked, 0, .03)
        if locked:
            for j in range(8):
                tt = t + j * .25
                if j % 4 == 0:
                    mx.add(S.kick(), tt, .95, 0, .05)
                if j % 4 == 2 and b >= 9:
                    mx.add(S.snap(), tt, .5, 0, .15)
                mx.add(S.shaker(), tt, .5 if j % 2 else .3, .3, .1)
                if b >= 9:
                    mx.add(S.pluck(ch[(j * 2) % 3] + 24, .5), tt, .3, .5 * (-1) ** j, .5)
                if j in (3, 6):
                    mx.add(S.bass(root, .4), tt, .6, 0, .03)
    mx.add(S.thud(46, 2.2), KNOCK, 2.0, 0, .5)
    mx.add(S.snap(), KNOCK, 1.0, 0, .5)
    mx.write(path)


def build():
    import bpy
    from shorts.blender import stage as B
    B.reset()
    c = B.srgb
    makers = [B.clay, B.wood, B.wool, B.glaze]
    hues = [(238, 74, 60), (248, 152, 40), (250, 206, 74), (112, 196, 88), (28, 176, 156), (44, 168, 226),
            (62, 98, 226), (124, 82, 214), (196, 74, 190), (240, 88, 140), (232, 116, 84), (90, 200, 190)]
    brass = B.hammered("brass", c(255, 190, 90))
    cream = B.clay("cream", c(250, 232, 200))
    board_m = B.wood("board", c(172, 104, 58))
    rope_m = B.wool("rope", c(226, 196, 150))
    wall = B.plaster("floor", c(40, 74, 104))
    B.mesh("floor", [(-14, -14, -3.2), (14, -14, -3.2), (14, 20, -3.2), (-14, 20, -3.2)], [(0, 1, 2, 3)], wall)
    root = B.empty("root")
    CW, CD = 1.62, 1.95
    b = B.place(B.box_mesh("board", 5.15, 8.1, .3), "board", board_m, False, .07, 3, root)
    b.location = (0, 0, 0)
    for x in (-2.38, 2.38):
        for y in (-3.85, 3.85):
            r = B.place(B.rod_mesh("rope", .055, 12), "rope", rope_m, True, 0, 1, root)
            r.location = (x, y, -.05)
            k = B.place(B.ball_mesh("knot", .13, 20), "knot", rope_m, index=2, parent=root)
            k.location = (x, y, .06)
    rods, bases, tips = [], [], []
    HT = 1.12
    for m in range(N):
        x, y = (m % 3 - 1) * CW, (1.5 - m // 3) * CD
        mat = makers[(m + m // 3) % 4](f"m{m}", c(*hues[m]))
        w0, w1, d0, d1 = .52, .27, .40, .22
        v = [(-w0, -d0, 0), (w0, -d0, 0), (w0, d0, 0), (-w0, d0, 0), (-w1, -d1, HT), (w1, -d1, HT), (w1, d1, HT), (-w1, d1, HT)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        base = B.mesh(f"base{m}", v, f, mat, False, .06, m, root)
        base.location = (x, y, .0)
        face = B.mesh(f"face{m}", [(-.36, 0, .16), (.36, 0, .16), (.20, 0, .98), (-.20, 0, .98)], [(0, 1, 2, 3)], cream, False, 0, m, base)
        sol = face.modifiers.new("s", "SOLIDIFY")
        sol.thickness = .05
        face.rotation_euler = (-math.atan2(d0 - d1, HT), 0, 0)
        face.location = (0, -d0 - .015, 0)
        piv = B.empty(f"piv{m}", base)
        piv.location = (0, -d0 - .10, .22)
        rod = B.place(B.rod_mesh(f"rod{m}", .026, 1.52, 16), f"rod{m}", brass, True, 0, m, piv)
        wt = B.place(B.box_mesh(f"w{m}", .27, .12, .24), f"w{m}", brass, False, .03, m, piv)
        wt.location = (0, 0, .92)
        tip = B.place(B.ball_mesh(f"tip{m}", .135, 32), f"tip{m}", mat, index=m, parent=piv)
        tip.location = (0, 0, 1.55)
        rods.append(piv)
        bases.append(base)
        tips.append(tip)
    B.area((-5, -6, 9), (0, 0, 0), 2.6, 1500, (1, .9, .76))
    B.area((6, -3, 6), (0, 0, 0), 4, 620, (.6, .74, 1))
    B.area((0, 8, 6), (0, 0, .5), 4, 700, (1, .62, .76))
    cam = B.camera(60)
    home = [(m % 3 - 1) * CW for m in range(N)]
    rngk = np.random.default_rng(3).normal(0, 1, N)

    def pose(t):
        out = []
        ph = phase(t)
        z = np.exp(1j * ph).mean()
        o = abs(z)
        # Reaction of the board: it moves against the summed swing.
        k = (t % DUR) - KNOCK
        jolt = math.exp(-k / .5) * math.sin(k * 17) if 0 <= k < 4 else 0
        # Fades out before the loop point, so the board is where it started.
        sx = -.34 * float(np.sin(ph).mean()) * (o ** .5) + .10 * jolt
        out.append((root, "location", (sx, .05 * jolt, -.16 * abs(jolt))))
        out.append((root, "rotation_euler", (.05 * jolt, .02 * float(np.sin(ph).mean()) + .05 * jolt, 0)))
        near = [min((abs(t % DUR - te) for te, q, _ in EV if q == m and 0 <= t % DUR - te < .4), default=9) for m in range(N)]
        for m in range(N):
            out.append((rods[m], "rotation_euler", (-.27, .62 * math.sin(ph[m]), 0)))
            hop = .22 * abs(math.exp(-k / .35) * math.sin(k * 12 + m)) if 0 <= k < 2.5 else 0
            pop = 1 + .055 * math.exp(-near[m] / .06)
            y = (1.5 - m // 3) * CD
            out.append((bases[m], "location", (home[m], y, hop)))
            out.append((bases[m], "rotation_euler", (0, .05 * rngk[m] * hop * 4, .25 * rngk[m] * hop)))
            out.append((bases[m], "scale", (2 - pop, 2 - pop, pop)))
            g = 1 + .45 * math.exp(-near[m] / .09)
            out.append((tips[m], "scale", (g, g, g)))
        a = 2 * math.pi * t / DUR
        push = .5 - .5 * math.cos(a)
        B.aim(cam, (1.5 * math.sin(a), -13.6 + .5 * push, 12.4 - 1.4 * push), (0, -.15, .05 + .05 * jolt), .02 * math.sin(a))
        out += [(cam, "location", tuple(cam.location)), (cam, "rotation_euler", tuple(cam.rotation_euler))]
        return out

    return pose


def main():
    from shorts.blender import stage as B
    B.render(NAME, build(), DUR, B.args())


if __name__ == "__main__":
    if "--sound" in sys.argv:
        from shorts.common.video import out_dir
        audio(out_dir(NAME) / "sound.wav")
    else:
        main()
