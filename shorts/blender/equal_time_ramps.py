"""Equal-time ramps: on a cycloid, every height takes the same time.

Seven balls run on cycloid ramps. Whatever height a ball starts from, it needs
exactly half a second to reach the bottom, so balls released together strike
together. Holding some balls at the top for a moment turns the same motion into
off-beats and rolling arpeggios.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

NAME = "equal_time_ramps"
DUR = 32.0
LANES = 7
HOP = 1.0               # up and down again, for every height
A = 2.35                # rolling-circle radius of the cycloid
CAPTION = "Different heights. Same time."
CHORDS = [(45, [57, 60, 64, 69, 72, 76, 81]), (41, [57, 60, 65, 69, 72, 77, 81]),
          (48, [55, 60, 64, 67, 72, 76, 79]), (43, [55, 59, 62, 67, 71, 74, 79])]
UP = np.arange(LANES) / (LANES - 1)
SHAPES = [.30 + .66 * UP, .96 - .66 * UP, .96 - 1.32 * np.abs(UP - .5), .30 + 1.32 * np.abs(UP - .5),
          np.where(np.arange(LANES) % 2, .95, .42), np.where(np.arange(LANES) % 2, .42, .95),
          .34 + .6 * np.abs(np.sin(np.arange(LANES) * 2.4)), .30 + .66 * UP]


def offsets(sec):
    """Delay of each lane inside the beat, for the four 8-second sections."""
    i = np.arange(LANES)
    return [np.zeros(LANES), (i % 2) * .5, i * .125, np.zeros(LANES)][sec % 4]


def plan():
    """For each lane: strike times and the height of the hop that follows each one."""
    out = []
    for i in range(LANES):
        hits, hts = [], []
        for beat in range(32):
            hits.append(beat + offsets(beat // 8)[i])
            s = SHAPES[beat % 8][i]
            if beat // 8 == 2:
                s = .5 + .45 * (i / 6 if beat % 2 else 1 - i / 6)
            if beat >= 28:
                s = [.55, .7, .85, SHAPES[-1][i]][beat - 28] if beat < 31 else SHAPES[-1][i]
            hts.append(float(s))
        # Changing section can ask for less than one hop between strikes: drop that strike.
        keep = [0]
        for k in range(1, 32):
            if hits[k] - hits[keep[-1]] >= HOP - 1e-6:
                keep.append(k)
        while hits[0] + DUR - hits[keep[-1]] < HOP - 1e-6:
            keep.pop()
        out.append(([hits[k] for k in keep], [hts[k] for k in keep]))
    return out


PLAN = plan()


def ball(i, t):
    """Arc position (0 bottom, 1 top of the ramp), age of the last strike and its height."""
    t = t % DUR
    hits, hts = PLAN[i]
    k = int(np.searchsorted(hits, t + 1e-9)) - 1
    t0 = hits[k] if k >= 0 else hits[-1] - DUR
    h = hts[k]
    t1 = hits[k + 1] if k + 1 < len(hits) else hits[0] + DUR
    wait = t1 - t0 - HOP
    u = t - t0
    if u < HOP / 2:
        s = math.sin(math.pi * u / HOP)
    elif u < HOP / 2 + wait:
        s = 1.0
    else:
        s = math.sin(math.pi * (u - wait) / HOP)
    return h * s, u, h


def events():
    return sorted((t, i, h) for i in range(LANES) for t, h in zip(*PLAN[i]))


def audio(path):
    from shorts.common import synth as S
    m = S.Mix(DUR)
    for t, i, h in events():
        root, ch = CHORDS[int(t / 2 + 1e-6) % 4]
        together = 8 <= t < 24
        m.add(S.marimba(ch[i]), t, (.62 if together else .40) * (.8 + .4 * h), i / 4.5 - .67, .4)
        m.add(S.bell(ch[i] + 12), t, .13, i / 4.5 - .67, .6)
        m.add(S.wood(1500 + 90 * i), t, .16, i / 4.5 - .67, .2)
        # Rolling down: a soft rumble that rises into the strike.
        d = .5
        m.add(S.hiss(d, 250, 1400) * np.linspace(0, 1, int(d * S.SR)) ** 2, t - d, .22, i / 4.5 - .67, .1)
    for b in range(16):
        t = 2.0 * b
        root, ch = CHORDS[b % 4]
        m.add(S.pad(ch[:3], 2.0), t, .45, 0, .5)
        sec = b // 4
        for j in range(8):
            tt = t + j * .25
            if j % 4 == 0:
                m.add(S.kick(), tt, 1.0 if sec != 0 or b > 1 else .7, 0, .05)
            if j % 4 == 2 and sec >= 1:
                m.add(S.snap(), tt, .42, 0, .15)
            if sec >= 1 or b >= 2:
                m.add(S.shaker(), tt, .5 if j % 2 else .28, .3, .1)
            if j in (0, 3, 6):
                m.add(S.bass(root, .45), tt, .72, 0, .03)
    m.write(path)


def cycloid(s):
    """Point on the ramp: depth away from the strike bar, and height; s = share of the arc."""
    psi = 2 * math.asin(min(1, s))
    return A * (psi + math.sin(psi)), A * (1 - math.cos(psi)), psi / 2


def build():
    from shorts.blender import stage as B
    B.reset()
    c = B.srgb
    hues = [(236, 62, 58), (246, 134, 40), (250, 204, 66), (86, 190, 104), (30, 170, 186), (66, 104, 232), (176, 78, 210)]
    makers = [B.clay, B.glaze, B.wool, B.stone, B.glaze, B.wool, B.clay]
    trough = [B.wood("ramp0", c(232, 190, 134)), B.wood("ramp1", c(188, 126, 78))]
    dark = B.wood("frame", c(74, 40, 34))
    wall = B.plaster("wall", c(44, 104, 112))
    B.mesh("floor", [(-16, -9, -1.0), (16, -9, -1.0), (16, 22, -1.0), (-16, 22, -1.0)], [(0, 1, 2, 3)], wall)
    B.mesh("wall", [(-16, 9.6, -1), (16, 9.6, -1), (16, 9.6, 22), (-16, 9.6, 22)], [(0, 1, 2, 3)], wall)
    GAP, R, HW = .76, .29, .35
    X = [(i - (LANES - 1) / 2) * GAP for i in range(LANES)]
    balls, bars, rings = [], [], []
    M = 90
    for i in range(LANES):
        # A U-shaped channel swept along the cycloid.
        prof = [(-HW, .20), (-HW + .05, .20)] + [(R * 1.02 * math.sin(a), R * 1.02 * (1 - math.cos(a))) for a in np.linspace(-1.05, 1.05, 13)] + [(HW - .05, .20), (HW, .20), (HW, -.17), (-HW, -.17)]
        v, f = [], []
        for q in range(M + 1):
            s = math.sin(math.pi / 2 * q / M) if q else 0
            y, z, th = cycloid(min(s, .999))
            for px, pn in prof:
                v.append((px, y - pn * math.sin(th), z + pn * math.cos(th)))
        L = len(prof)
        for q in range(M):
            f += [(q * L + j, q * L + (j + 1) % L, (q + 1) * L + (j + 1) % L, (q + 1) * L + j) for j in range(L)]
        f += [tuple(range(L))[::-1], tuple(range(M * L, (M + 1) * L))]
        o = B.mesh(f"ramp{i}", v, f, trough[i % 2], False, .012, i)
        o.location.x = X[i]
        mat = makers[i](f"ball{i}", c(*hues[i]))
        # Stripes of a second colour make the rolling visible.
        b = B.place(B.ball_mesh(f"ball{i}", R, 56), f"ball{i}", mat, index=i)
        band = B.clay(f"band{i}", c(252, 236, 208))
        import bmesh, bpy
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, segments=56, radius1=R * 1.012, radius2=R * 1.012, depth=.085)
        me = bpy.data.meshes.new("band")
        bm.to_mesh(me)
        bm.free()
        for ax in ((0, 0, 0), (math.pi / 2, 0, 0)):
            r = B.place(me, "band", band, True, 0, i, b)
            r.rotation_euler = ax
        balls.append(b)
        bar = B.place(B.box_mesh(f"bar{i}", GAP * .90, .30, 1.0 - .055 * i), f"bar{i}", B.hammered(f"bar{i}", c(*hues[i]), 5), False, .05, i)
        bars.append(bar)
    B.place(B.box_mesh("sill", GAP * LANES + .3, 1.1, .5), "sill", dark, False, .06, 1).location = (0, -.55, -.52)
    B.area((-6, -7, 11), (0, 3, 2), 2.8, 2300, (1, .9, .76))
    B.area((7, -5, 6), (0, 2, 1.5), 4, 850, (.62, .76, 1))
    B.area((0, 7.5, 9.5), (0, 3, 1), 3, 600, (1, .66, .74))
    cam = B.camera(58)
    ev = events()

    def pose(t):
        out = []
        tm = t % DUR
        big = sum(.02 * h * math.exp(-(tm - te) / .08) * math.sin((tm - te) * 62) for te, i, h in ev if 0 <= tm - te < .45)
        for i in range(LANES):
            s, age, h = ball(i, t)
            y, z, th = cycloid(s)
            out.append((balls[i], "location", (X[i], y - R * math.sin(th), z + R * math.cos(th))))
            # Rolling without slipping: angle = arc length / radius.
            out.append((balls[i], "rotation_euler", (-4 * A * s / R, 0, 0)))
            kick = math.exp(-age / .16) * math.cos(age * 26) * min(1, age / .012)
            out.append((bars[i], "location", (X[i], -R - .16 - .17 * h * kick, .74)))
            out.append((bars[i], "rotation_euler", (.16 * h * kick, 0, 0)))
        a = 2 * math.pi * t / DUR
        B.aim(cam, (1.7 * math.sin(a), -14.0 + .6 * math.cos(2 * a), 10.6), (0, 3.1, 1.62 + big), .015 * math.sin(a))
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
