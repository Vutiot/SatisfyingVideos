"""Shared Blender set-up: textured materials, lights, baking and rendering.

Runs inside Blender 4.3 or newer (or the bpy module). Each scene module offers
build() -> pose, where pose(t) sets every moving object for time t.
"""
import math
import os
import sys
import time

import bpy

W, H, FPS = 1080, 1920, 60


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    s = bpy.context.scene
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.055, .05, .085, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    return s


def night():
    """Near-black surroundings, one warm key light and a gold rim."""
    bpy.context.scene.world.node_tree.nodes["Background"].inputs[0].default_value = (.0016, .0024, .0036, 1)
    area((-6, -7, 11), (0, 0, 3), 2.2, 2600, (1, .93, .82))
    area((7, 3, 6), (0, 0, 3), 3, 1200, (1, .80, .55))
    area((3, -12, 0), (0, 0, 3), 5, 160, (.7, .82, 1))


def srgb(r, g, b):
    f = lambda c: (c / 255 / 12.92) if c <= 10 else ((c / 255 + .055) / 1.055) ** 2.4
    return f(r), f(g), f(b), 1


class Nodes:
    """Terse helper for shader graphs."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.bsdf = next(n for n in self.t.nodes if n.type == "BSDF_PRINCIPLED")
        co = self.add("ShaderNodeTexCoord")
        info = self.add("ShaderNodeObjectInfo")
        # Every object gets its own slice of the texture.
        off = self.add("ShaderNodeVectorMath")
        off.operation = "ADD"
        mul = self.math("MULTIPLY", info.outputs["Object Index"], 3.7)
        self.link(co.outputs["Object"], off.inputs[0])
        self.link(mul, off.inputs[1])
        self.co = off.outputs[0]

    def add(self, kind, **kw):
        n = self.t.nodes.new(kind)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def put(self, sock, v):
        if hasattr(v, "is_output"):
            self.link(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=0.0, c=0.0):
        n = self.add("ShaderNodeMath", operation=op)
        for s, v in zip(n.inputs, (a, b, c)):
            self.put(s, v)
        return n.outputs[0]

    def noise(self, scale, detail=8.0, rough=.6, stretch=None, distort=0.0):
        n = self.add("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        n.inputs["Distortion"].default_value = distort
        self.link(self.stretched(stretch), n.inputs["Vector"])
        return n.outputs[0]

    def stretched(self, s):
        if not s:
            return self.co
        n = self.add("ShaderNodeVectorMath", operation="MULTIPLY")
        self.link(self.co, n.inputs[0])
        n.inputs[1].default_value = s
        return n.outputs[0]

    def cells(self, scale, feature="F1", stretch=None):
        n = self.add("ShaderNodeTexVoronoi", feature=feature)
        n.inputs["Scale"].default_value = scale
        self.link(self.stretched(stretch), n.inputs["Vector"])
        return n.outputs["Distance"]

    def ramp(self, fac, stops):
        n = self.add("ShaderNodeValToRGB")
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(.5)
        for el, (p, c) in zip(e, stops):
            el.position, el.color = p, c
        self.link(fac, n.inputs[0])
        return n.outputs[0]

    def bump(self, height, strength, dist, below=None):
        n = self.add("ShaderNodeBump")
        n.inputs["Strength"].default_value = strength
        n.inputs["Distance"].default_value = dist
        self.link(height, n.inputs["Height"])
        if below is not None:
            self.link(below, n.inputs["Normal"])
        return n.outputs[0]

    def done(self, color, rough, normal=None, metal=0.0, coat=0.0, sheen=0.0):
        i = self.bsdf.inputs
        self.put(i["Base Color"], color)
        self.put(i["Roughness"], rough)
        self.put(i["Metallic"], metal)
        i["Coat Weight"].default_value = coat
        i["Coat Roughness"].default_value = .12
        i["Sheen Weight"].default_value = sheen
        if normal is not None:
            self.link(normal, i["Normal"])
        return self.m


def shade(c, k):
    return tuple(min(1, max(0, v * k)) for v in c[:3]) + (1,)


def clay(name, c):
    n = Nodes(name)
    big, fine = n.noise(3.2, 6), n.noise(42, 6, .7)
    pits = n.cells(17)
    col = n.ramp(big, [(.3, shade(c, .62)), (.52, c), (.72, shade(c, 1.35))])
    b = n.bump(fine, .55, .03)
    b = n.bump(n.math("SMOOTH_MIN", pits, .28, .1), .7, .07, b)
    return n.done(col, .88, n.bump(big, .5, .12, b))


def wood(name, c):
    n = Nodes(name)
    grain = n.noise(3.0, 10, .62, (1.2, 9, 9), 1.4)
    fine = n.noise(12, 6, .7, (1, 22, 22))
    col = n.ramp(grain, [(.34, shade(c, .34)), (.47, shade(c, .8)), (.6, c), (.75, shade(c, 1.3))])
    return n.done(col, .52, n.bump(grain, .6, .05, n.bump(fine, .5, .02)), coat=.15)


def wool(name, c):
    n = Nodes(name)
    # Knit: slanted loops in alternating columns.
    sep = n.add("ShaderNodeSeparateXYZ")
    n.link(n.co, sep.inputs[0])
    x, z = sep.outputs[0], sep.outputs[2]
    col_ = n.math("PINGPONG", n.math("MULTIPLY", x, 9.0), .5)
    slant = n.math("ADD", n.math("MULTIPLY", z, 13.0), n.math("MULTIPLY", col_, 1.5))
    loop = n.math("ABSOLUTE", n.math("SINE", n.math("MULTIPLY", slant, math.pi)))
    edge = n.math("SINE", n.math("MULTIPLY", col_, 2 * math.pi))
    knit = n.math("MULTIPLY", n.math("POWER", loop, .6), n.math("POWER", n.math("ABSOLUTE", edge), .5))
    fuzz = n.noise(70, 5, .8)
    tone = n.math("ADD", n.math("MULTIPLY", knit, .75), n.math("MULTIPLY", fuzz, .3))
    col = n.ramp(tone, [(.1, shade(c, .3)), (.5, c), (.95, shade(c, 1.4))])
    return n.done(col, .95, n.bump(knit, 1.0, .07, n.bump(fuzz, .8, .03)), sheen=.6)


def glaze(name, c, crack=(1, .95, .85, 1)):
    n = Nodes(name)
    e = n.cells(4.2, "DISTANCE_TO_EDGE")
    e2 = n.cells(11, "DISTANCE_TO_EDGE")
    pool = n.noise(2.6, 5)
    base = n.ramp(pool, [(.3, shade(c, .55)), (.55, c), (.75, shade(c, 1.45))])
    line = n.ramp(n.math("MINIMUM", e, n.math("MULTIPLY", e2, 1.6)), [(.012, (1, 1, 1, 1)), (.035, (0, 0, 0, 1))])
    mix = n.add("ShaderNodeMix", data_type="RGBA")
    n.link(line, mix.inputs["Factor"])
    n.link(base, mix.inputs[6])
    mix.inputs[7].default_value = crack
    inv = n.math("SUBTRACT", 1.0, line)
    return n.done(mix.outputs[2], .22, n.bump(inv, .7, .05, n.bump(pool, .3, .1)), coat=.6)


def hammered(name, c, scale=6.5):
    n = Nodes(name)
    d = n.cells(scale, "SMOOTH_F1")
    scr = n.noise(9, 6, .7, (1, 26, 26))
    col = n.ramp(n.noise(4, 6), [(.3, shade(c, .5)), (.6, c), (.8, shade(c, 1.25))])
    return n.done(col, n.math("ADD", .22, n.math("MULTIPLY", scr, .25)), n.bump(d, .8, .12, n.bump(scr, .25, .02)), metal=1.0)


def stone(name, c):
    n = Nodes(name)
    veins = n.noise(2.2, 12, .7, distort=1.6)
    chips = n.cells(9)
    fine = n.noise(55, 4, .7)
    col = n.ramp(veins, [(.32, shade(c, .5)), (.5, c), (.56, shade(c, 1.8)), (.62, c), (.8, shade(c, .7))])
    return n.done(col, .7, n.bump(chips, .5, .08, n.bump(fine, .6, .02)))


def plaster(name, c):
    n = Nodes(name)
    trowel = n.noise(1.1, 10, .62, (1, 1, 2.2), .8)
    fine = n.noise(26, 6, .7)
    col = n.ramp(trowel, [(.3, shade(c, .6)), (.55, c), (.75, shade(c, 1.35))])
    return n.done(col, .93, n.bump(trowel, .75, .25, n.bump(fine, .4, .03)))


def mesh(name, verts, faces, mat, smooth=False, bevel=0.0, index=0, parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    return place(me, name, mat, smooth, bevel, index, parent)


def place(me, name, mat, smooth=False, bevel=0.0, index=0, parent=None):
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if mat and not me.materials:
        me.materials.append(mat)
    if smooth:
        me.shade_smooth()
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments, b.limit_method = bevel, 3, "ANGLE"
        b.harden_normals = False
    o.pass_index = index
    o.parent = parent
    return o


def empty(name, parent=None):
    o = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    return o


def box_mesh(name, sx, sy, sz):
    """Centred in x and y, top at z = 0."""
    x, y = sx / 2, sy / 2
    v = [(-x, -y, -sz), (x, -y, -sz), (x, y, -sz), (-x, y, -sz), (-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def ball_mesh(name, r, seg=48):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=r)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    return me


def rod_mesh(name, r, length, seg=24):
    """Along +z from the origin."""
    import bmesh
    from mathutils import Matrix
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=length,
                          matrix=Matrix.Translation((0, 0, length / 2)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    return me


def area(loc, target, size, power, color=(1, 1, 1)):
    from mathutils import Vector
    l = bpy.data.lights.new("a", "AREA")
    l.size, l.energy, l.color = size, power, color
    o = bpy.data.objects.new("a", l)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


def camera(lens=70):
    c = bpy.data.cameras.new("c")
    c.lens, c.sensor_fit, c.sensor_height = lens, "VERTICAL", 36
    o = bpy.data.objects.new("c", c)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.camera = o
    return o


def aim(cam, loc, target, roll=0.0):
    from mathutils import Matrix, Vector
    q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")
    cam.location = loc
    cam.rotation_euler = (q.to_matrix() @ Matrix.Rotation(roll, 3, "Z")).to_euler()


class Baker:
    """Collects per-frame transforms and writes keyframes for the asked range only."""

    def __init__(self):
        self.last = {}

    def key(self, o, path, value, frame):
        setattr(o, path, value)
        k = (o.name, path)
        v = tuple(value)
        prev = self.last.get(k)
        if prev and prev[1] == v:          # still: remember, but only key the ends of the pause
            self.last[k] = (frame, v, True)
            return
        if prev and prev[2]:
            setattr(o, path, prev[1])
            o.keyframe_insert(path, frame=prev[0])
            setattr(o, path, value)
        o.keyframe_insert(path, frame=frame)
        self.last[k] = (frame, v, False)


def gpu(scene):
    """Use the fastest backend available; fall back to the processor."""
    scene.cycles.device = "CPU"
    try:
        p = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU"
    for kind in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
        try:
            p.compute_device_type = kind
            p.get_devices()
        except TypeError:
            continue
        found = [d for d in p.devices if d.type == kind]
        if found:
            for d in p.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return kind
    return "CPU"


def render(name, pose, duration, argv):
    """argv: --out DIR --start F --end F --scale PCT --samples N --step N --frames a,b,c"""
    a = dict(zip(argv[::2], argv[1::2]))
    s = bpy.context.scene
    total = int(round(duration * FPS))
    step = int(a.get("--step", 1))
    frames = ([int(x) for x in a["--frames"].split(",")] if "--frames" in a else
              list(range(int(a.get("--start", 0)), min(total, int(a.get("--end", total))), step)))
    out = os.path.abspath(a.get("--out", os.path.join("build", name, "frames")))
    os.makedirs(out, exist_ok=True)
    s.render.engine = "CYCLES"
    dev = gpu(s)
    s.cycles.samples = int(a.get("--samples", 96))
    s.cycles.use_adaptive_sampling = True
    s.cycles.adaptive_threshold = .02
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPTIX" if dev == "OPTIX" else "OPENIMAGEDENOISE"
    s.cycles.max_bounces = 5
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = W, H
    s.render.resolution_percentage = int(a.get("--scale", 100))
    s.render.fps = FPS
    s.render.use_motion_blur = "--still" not in a
    s.render.motion_blur_shutter = .45 * step
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.image_settings.compression = 15
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Punchy"
    todo = [f for f in frames if not os.path.exists(os.path.join(out, f"{f:05d}.png"))]
    print(f"{name}: {len(todo)} of {len(frames)} frames to render on {dev}", flush=True)
    if not todo:
        return
    # Frame numbers are shifted so that frame -1 exists for motion blur at the seam.
    k = Baker()
    need = sorted({g for f in todo for g in (f - 1, f, f + 1)})
    for g in need:
        for o, path, v in pose(g / FPS):
            k.key(o, path, v, g + 10)
    t0 = time.time()
    for i, f in enumerate(todo):
        s.frame_set(f + 10)
        tmp = os.path.join(out, f"part_{f:05d}.png")
        s.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        os.replace(tmp, os.path.join(out, f"{f:05d}.png"))   # a finished name means a finished frame
        if i % 20 == 0 or i == len(todo) - 1:
            el = time.time() - t0
            print(f"{name}: {i + 1}/{len(todo)}  {el / (i + 1):.2f} s/frame  "
                  f"{(len(todo) - i - 1) * el / (i + 1) / 60:.0f} min left", flush=True)


def args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
