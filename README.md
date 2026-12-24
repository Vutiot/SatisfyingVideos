# SatisfyingVideos

Looping vertical Shorts (1080 x 1920, 60 fps) in which geometry plays the music.
In every video one set of equations decides both what moves and which note sounds.

| Technique | Videos |
| --- | --- |
| Blender | `rolling_polygons`, `chaos_to_sync`, `equal_time_ramps` |
| Painted (dry gouache) | `interval_flowers`, `times_table_heart`, `pendulum_wave` |
| Sand | `singing_sand`, `zen_garden`, `bell_curve` |
| Chalk, percolation | `moving_dots`, `first_passage`, `invasion`, `threshold`, `falling_water` |
| Chalk, fractals | `julia`, `one_turn`, `dust_tree`, `dragon_fold`, `endless_circles` |
| Chalk, bouncing balls | `melody_drop`, `bounce_wave`, `ring_escape`, `butterfly_balls`, `elastic_star` |

## Make a video

    pip install -r requirements.txt            # ffmpeg is also needed
    python -m shorts.painted.interval_flowers  # writes build/interval_flowers/interval_flowers.mp4
    python -m shorts.sand.singing_sand

The Blender videos need three steps. An interrupted render continues where it stopped.

    blender -b -P shorts/blender/rolling_polygons.py -- --samples 96
    blender -b -P shorts/blender/encode.py -- build/rolling_polygons/frames raw.mp4
    python -m shorts.blender.finish rolling_polygons raw.mp4
