"""Chaos to sync: twelve pendulums on one hanging frame fall into step.

Each pendulum pushes the frame a little and the frame pushes back on all of
them (the Kuramoto model of coupled oscillators). Every tick has its own note,
so scattered notes gather into one chord. A knock on the frame scatters them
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


def labels(t):
    """Title, label, number and progress for the overlay."""
    return "Nobody conducts.", "They still agree.", "IN STEP", f"{100 * order(t):.0f} %", t / DUR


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
            for j in range(4):
                mx.add(S.thud(58, 1.2), t + j * .5, .45 if j % 2 == 0 else .25, 0, .2)
                if b >= 9:
                    mx.add(S.pluck(ch[(j * 2) % 3] + 24, .5), t + j * .5 + .25, .28, .5 * (-1) ** j, .5)
    mx.add(S.thud(46, 2.2), KNOCK, 1.6, 0, .5)
    mx.write(path)


def build():
    from shorts.blender import stage as B
    B.reset()
    c = B.srgb
    ivory = c(236, 226, 206)
    skins = [B.clay("clay", ivory), B.wood("wood", c(226, 200, 160)), B.wool("wool", ivory), B.glaze("glaze", c(240, 234, 220), (.10, .06, .03, 1))]
    gold, wire = B.hammered("gold", c(255, 184, 82), 9), B.hammered("wire", c(255, 190, 96), 3)
    root = B.empty("root")
    CW, RISE, L = 1.95, 1.66, 1.02
    # One frame of thin wire: four rails carried by two hangers.
    for q in range(4):
        w = B.place(B.rod_mesh(f"rail{q}", .014, 5.6, 12), f"rail{q}", wire, True, 0, q, root)
        w.rotation_euler, w.location = (0, math.pi / 2, 0), (-2.8, 0, q * RISE)
    for x in (-2.8, 2.8):
        w = B.place(B.rod_mesh("hanger", .014, 3 * RISE, 12), "hanger", wire, True, 0, 5, root)
        w.location = (x, 0, 0)
    pivots, balls, beads, home = [], [], [], []
    for m in range(N):
        at = ((m % 3 - 1) * CW, 0, (3 - m // 3) * RISE)
        piv = B.empty(f"piv{m}", root)
        piv.location = at
        B.place(B.rod_mesh(f"rod{m}", .013, L, 12), f"rod{m}", wire, True, 0, m, piv)
        ball = B.place(B.ball_mesh(f"ball{m}", .235, 48), f"ball{m}", skins[(m + m // 3) % 4], index=m, parent=piv)
        ball.location = (0, 0, L)
        bead = B.place(B.ball_mesh(f"bead{m}", .075, 24), f"bead{m}", gold, index=m, parent=root)
        bead.location = at
        pivots.append(piv)
        balls.append(ball)
        beads.append(bead)
        home.append(at)
    B.night()
    cam = B.camera(72)

    def pose(t):
        out = []
        ph = phase(t)
        mean = float(np.sin(ph).mean())
        k = (t % DUR) - KNOCK
        jolt = math.exp(-k / .5) * math.sin(k * 17) if 0 <= k < 4 else 0
        # Reaction of the frame: it moves against the summed swing.
        out.append((root, "location", (-.20 * mean * order(t) ** .5 + .13 * jolt, 0, -.10 * abs(jolt))))
        out.append((root, "rotation_euler", (0, .010 * mean + .035 * jolt, 0)))
        for m in range(N):
            ago = min((t % DUR - te for te, q, _ in EV if q == m and 0 <= t % DUR - te < .5), default=9)
            out.append((pivots[m], "rotation_euler", (0, .62 * math.sin(ph[m]), 0)))
            g = 1 + .16 * math.exp(-ago / .08)
            out.append((balls[m], "scale", (g, g, g)))
            # The ball rolls a little on its rod, which keeps its texture alive.
            out.append((balls[m], "rotation_euler", (0, 0, 2 * math.pi * t / DUR * 2 + m)))
            g = 1 + 1.3 * math.exp(-ago / .10)
            out.append((beads[m], "scale", (g, g, g)))
        a = 2 * math.pi * t / DUR
        push = .5 - .5 * math.cos(a)
        B.aim(cam, (1.1 * math.sin(a), -27.9 + push, 5.0 + .3 * math.cos(a)), (0, 0, 2.72), .008 * math.sin(a))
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
