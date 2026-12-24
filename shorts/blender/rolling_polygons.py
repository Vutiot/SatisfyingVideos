"""Rolling polygons: sides = beats.

Four prisms with the same perimeter tumble along thin wires. One full turn
lasts one bar, so an n-sided shape lands n times per bar and all four land
together on the downbeat. The tumble is the real pivot motion of a solid prism:
it slows over its corner and slams down.

  python -m shorts.blender.rolling_polygons --sound        soundtrack
  blender -b -P shorts/blender/rolling_polygons.py -- ...  frames
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

NAME = "rolling_polygons"
BAR, BARS = 2.4, 12
DUR = BAR * BARS
P = 3.9                                    # shared perimeter
LANES = [3, 4, 5, 6]                       # bottom to top
ENTER = [0, 1, 2, 3]                    # bar in which each shape lands
EXIT = 11                                  # bar in which all but the triangle leave
RISE = 1.66
KEEP = [-.2, .25, .501, .647, .798]        # share of spin a solid prism keeps at each landing
CHORDS = [(45, [57, 60, 64, 69, 76]), (41, [53, 60, 65, 69, 77]), (48, [55, 60, 64, 67, 76]), (43, [55, 62, 67, 71, 74])]


def active(lane, t):
    b = (t % DUR) / BAR
    return lane == 0 or ENTER[lane] <= b < EXIT + 1e-9


def events():
    """(time, lane, landing number, strength)."""
    ev = []
    for i, n in enumerate(LANES):
        for k in range(BARS * n):
            t = k * BAR / n
            b = k / n
            if i == 0 or ENTER[i] <= b <= EXIT:
                ev.append((t, i, k, 1 - max(0, KEEP[i]) ** 2))
    return sorted(ev)


def labels(t):
    """Title, label, number and progress for the overlay."""
    on = [str(n) for i, n in enumerate(LANES) if active(i, t)]
    return "One side,", "one beat", "BEATS PER BAR", "  ·  ".join(on), t / DUR


def _profile(n):
    """Tilt of a solid prism pivoting over one corner, as a table over one step."""
    R = 1 / (2 * n * math.sin(math.pi / n))
    k = (2 + math.cos(2 * math.pi / n)) / 6
    a, w2, T = math.pi / n, 9.81 / (R * (1 + k)), BAR / n
    th = np.linspace(-a, a, 4001)
    lo, hi = -30.0, 8.0
    for _ in range(80):
        e = math.exp((lo + hi) / 2)
        f = 1 / np.sqrt(e + 2 * w2 * (1 - np.cos(th)))
        c = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(th))])
        lo, hi = ((lo + hi) / 2, hi) if c[-1] > T else (lo, (lo + hi) / 2)
    return c / c[-1], th


PROFILE = [_profile(n) for n in LANES]


def dip(age):
    """How far a struck key sinks: quick down, springs back."""
    if age < 0 or age > .9:
        return 0.0
    return -math.exp(-age / .11) * math.sin(min(1, age / .035) * math.pi / 2) * math.cos(age * 21)


def tumble(lane, t):
    """Centre (x along the moving keys, height) and rotation."""
    n = LANES[lane]
    s, R = P / n, P / (2 * n * math.sin(math.pi / n))
    u = t / (BAR / n)
    k = math.floor(u + 1e-9)
    c, th = PROFILE[lane]
    a = float(np.interp(u - k, c, th))
    return k * s + R * math.sin(a), R * math.cos(a), -(k * 2 * math.pi / n + a + math.pi / n), k, (u - k) * BAR / n


def audio(path):
    from shorts.common import synth as S
    m = S.Mix(DUR)
    voices = [lambda n: S.marimba(n), S.marimba, S.kalimba, S.kalimba, S.bell]
    gain = [1.0, .8, .62, .5, .34]
    for t, i, k, e in events():
        root, ch = CHORDS[int(t / BAR + 1e-6) % 4]
        n = ch[i] - (12 if i == 0 else 0)
        # Later landings in the bar step around the chord so each shape sings a phrase.
        j = k % LANES[i]
        if i >= 2 and j % 2:
            n = ch[(i + j) % 5] + (12 if i == 4 else 0)
        acc = 1.15 if j == 0 else .85
        m.add(voices[i](n), t, gain[i] * acc, (-.25, .25, -.5, .5, 0)[i], .35)
        m.add(S.thud([62, 84, 118, 160, 230][i], .5 + e * .6), t, (.6 * e + .05) * [1, .7, .42, .28, .16][i] * acc, 0, .1)
    for b in range(BARS):
        root, ch = CHORDS[b % 4]
        t = b * BAR
        m.add(S.pad(ch[:3], BAR), t, .32 + .025 * b, 0, .5)
        m.add(S.bass(root, 1.1), t, .8, 0, .03)
        m.add(S.bass(root + 7, .5), t + BAR * 2 / 3, .5, 0, .03)
    for n in (57, 64, 69, 72, 76, 81):
        m.add(S.bell(n), EXIT * BAR, .4, 0, .7)
    m.add(S.thud(44, 1.8), EXIT * BAR, .8, 0, .4)
    m.write(path)


def build():
    import bpy
    from shorts.blender import stage as B
    s = B.reset()
    c = B.srgb
    ivory = c(236, 226, 206)
    mats = [B.clay("clay", ivory), B.wood("wood", c(226, 200, 160)), B.wool("wool", ivory), B.glaze("glaze", c(240, 234, 220), (.10, .06, .03, 1))]
    gold = B.hammered("gold", c(255, 184, 82), 9)
    inner = [gold] * 4
    wire_m = B.hammered("wire", c(255, 190, 96), 3)
    bpy.context.scene.world.node_tree.nodes["Background"].inputs[0].default_value = (.0016, .0024, .0036, 1)
    shapes, belts, kobj, crumbs, wires = [], [], [], [], []
    D = .95
    rng = np.random.default_rng(5)
    for i, n in enumerate(LANES):
        z = i * RISE
        side, R = P / n, P / (2 * n * math.sin(math.pi / n))

        def ring(r, y):
            return [(r * R * math.sin(math.pi / n + 2 * math.pi * j / n), y, -r * R * math.cos(math.pi / n + 2 * math.pi * j / n)) for j in range(n)]

        def prism(name, prof, mat, bev, par=None):
            v, f = [], []
            for r, y in prof:
                v += ring(r, y)
            for a in range(len(prof) - 1):
                f += [(a * n + j, a * n + (j + 1) % n, (a + 1) * n + (j + 1) % n, (a + 1) * n + j) for j in range(n)]
            f += [tuple(range(n))[::-1], tuple(range((len(prof) - 1) * n, len(prof) * n))]
            return B.mesh(name, v, f, mat, False, bev, i + 1, par)

        # Body with a carved frame, and a raised heart in a second material.
        h = D / 2
        o = prism(f"shape{i}", [(.78, -h + .09), (.80, -h), (1, -h), (1, h)][::1], mats[i], .028)
        prism(f"heart{i}", [(.60, -h - .035), (.62, -h + .15)], inner[i], .03, o)
        # One stud marks the leading corner, so the turning is easy to follow.
        a0 = math.pi / n
        st = B.place(B.ball_mesh(f"stud{i}", .055 + .012 * (8 - n) / 5, 24), f"stud{i}", inner[i], index=i, parent=o)
        st.location = (.89 * R * math.sin(a0) * .985, -h - .005, -.89 * R * math.cos(a0) * .985)
        shapes.append(o)
        belt = B.empty(f"belt{i}")
        belts.append(belt)
        # One bead on the wire for every side that lands.
        me = B.ball_mesh(f"bead{i}", .042, 16)
        ks = {}
        for k in range(-int(6 / side) - 2, int((BARS * P + 6) / side) + 3):
            ks[k] = B.place(me, f"bead{i}_{k}", gold, True, 0, k % n + 10 * i, belt)
            ks[k].location = (k * side, 0, z - .03)
        kobj.append(ks)
        w = B.place(B.rod_mesh(f"wire{i}", .014, 24, 12), f"wire{i}", wire_m, True, 0, i)
        w.rotation_euler = (0, math.pi / 2, 0)
        w.location = (-12, 0, z - .03)
        wires.append(w)
        pool = []
        for q in range([12, 10, 8, 0][i]):
            b = B.place(B.ball_mesh(f"c{i}{q}", float(rng.uniform(.010, .024)), 8), f"crumb{i}_{q}", gold, index=q)
            pool.append((b, rng.uniform(-1, 1), rng.uniform(.35, 1), rng.uniform(-1, .3), rng.uniform(-.5, .5)))
        crumbs.append(pool)

    B.area((-6, -7, 11), (0, 0, 3), 2.2, 2600, (1, .93, .82))
    B.area((7, 3, 6), (0, 0, 3), 3, 1200, (1, .80, .55))
    B.area((3, -12, 0), (0, 0, 3), 5, 160, (.7, .82, 1))
    cam = B.camera(72)
    ev = events()

    def pose(t):
        out = []
        bump_ = sum(.022 * e * math.exp(-(t - te) / .09) * math.sin((t - te) * 60)
                    for te, i, k, e in ev if i < 2 and 0 <= t - te < .5)
        push = math.sin(math.pi * min(1, max(0, (t - 14.4) / 14.4))) ** 2
        sway = math.sin(2 * math.pi * t / DUR)
        B.aim(cam, (.9 * sway, -27.6 + 1.0 * push, 5.2 + .3 * math.cos(2 * math.pi * t / DUR)), (0, 0, 2.38 + .5 * bump_), .008 * sway)
        out += [(cam, "location", tuple(cam.location)), (cam, "rotation_euler", tuple(cam.rotation_euler))]
        v = P / BAR
        for i, n in enumerate(LANES):
            z = i * RISE
            side, T = P / n, BAR / n
            x, h, rot, k, tau = tumble(i, t)
            out.append((belts[i], "location", (-v * t, 0, 0)))
            amp = [.11, .085, .06, .045, .03][i]
            on = active(i, t) if t >= 0 else i == 0
            # Keys struck in the last second.
            for kk in range(k - int(1 / T) - 2, k + 2):
                if kk not in kobj[i]:
                    continue
                te = kk * T
                struck = (i == 0 or (ENTER[i] * BAR - 1e-6 <= te <= EXIT * BAR + 1e-6))
                d = dip(t - te) * amp if struck else 0
                out.append((kobj[i][kk], "location", (kk * side, 0, z - .03 + d)))
            sink = dip(tau) * amp if on else 0
            out.append((wires[i], "location", (-12, 0, z - .03 + sink)))
            if on:
                loc = (x - v * t, 0, z + h + sink)
                ang = (0, -rot, 0)
            else:
                te, tx = ENTER[i] * BAR, EXIT * BAR
                if t < te:          # falls in front of the shelves and lands on the downbeat
                    q = te - t
                    _, h0, rot0, *_ = tumble(i, te)
                    x0 = tumble(i, te)[0] - v * te
                    y = -1.9 * min(1, q / .30) ** .8
                    loc = (x0 - .5 * q, y, z + h0 + 13 * q * q + 1.6 * min(q, .3)) if q < 1.0 else (0, -2, 24)
                    ang = (0, -rot0 + 5.5 * q, 0)
                else:               # thrown forward by its key
                    q = t - tx
                    _, h0, rot0, *_ = tumble(i, tx)
                    x0 = tumble(i, tx)[0] - v * tx
                    loc = (x0 + (-.9, .8, -.7, .9)[i - 1] * q, -4.4 * q, z + h0 + (4.6 + .3 * i) * q - 9.5 * q * q) if q < 2 else (0, -2, -14)
                    ang = (2.5 * q, -rot0 + 3.5 * q, 0)
            out += [(shapes[i], "location", loc), (shapes[i], "rotation_euler", ang)]
            pool = crumbs[i]
            half = len(pool) // 2
            for q, (b, ax, az, ay, off) in enumerate(pool):
                kk = k if (k % 2) == (q >= half) else k - 1
                age = t - kk * T
                te = kk * T
                hit = i == 0 or (ENTER[i] * BAR - 1e-6 <= te <= EXIT * BAR)
                if hit and age < .6 and half:
                    x0 = (kk - .5 + off) * side - v * t
                    out.append((b, "location", (x0 + ax * 1.5 * age, -D / 2 - .12 + ay * 1.2 * age, z + .03 + az * 3.0 * age - 8 * age * age)))
                else:
                    out.append((b, "location", (0, 1.9, -9)))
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
