"""Join rendered PNG frames into one near-lossless H.264 file with Blender's own encoder.

  blender -b -P shorts/blender/encode.py -- <frames folder> <output.mp4>
"""
import os
import sys

import bpy

src, dst = map(os.path.abspath, sys.argv[sys.argv.index("--") + 1:][:2])
names = sorted(f for f in os.listdir(src) if f[:5].isdigit() and f.endswith(".png"))
missing = [i for i in range(len(names)) if names[i] != f"{i:05d}.png"]
if not names or missing:
    sys.exit(f"Frames are missing, first gap at {missing[:1]}")
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
ed = s.sequence_editor_create()
strips = ed.strips if hasattr(ed, "strips") else ed.sequences
st = strips.new_image("f", os.path.join(src, names[0]), 1, 1)
for n in names[1:]:
    st.elements.append(n)
st.frame_final_duration = len(names)
s.frame_start, s.frame_end = 1, len(names)
s.render.fps = 60
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1080, 1920, 100
s.view_settings.view_transform = "Standard"      # the frames are already graded
s.view_settings.look = "None"
i = s.render.image_settings
if hasattr(i, "media_type"):
    i.media_type = "VIDEO"
i.file_format = "FFMPEG"
f = s.render.ffmpeg
f.format, f.codec, f.constant_rate_factor, f.ffmpeg_preset, f.gopsize = "MPEG4", "H264", "PERC_LOSSLESS", "GOOD", 30
s.render.filepath = dst
bpy.ops.render.render(animation=True)
print("Wrote", dst, len(names), "frames")
