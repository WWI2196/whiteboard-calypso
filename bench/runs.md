# Test runs (clips.toml)

Backend: c++. Error = largest corner error vs hand-marked corners (px). Correct = frames under 15 px at 1080p (scaled).

| # | Clip | angle | distance (m) | lighting | person | markers | Measured angle | Found | Correct | Median err | 95% err | Worst (frame) | ms/frame | FPS | Notes |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | demo_30deg_markers.mp4 | 30 | 3 | on | none | True | 31 deg | 100% | 100% | 0.6 | 0.7 | 0.7 (55) | 6.7 | 143 | synthetic demo clip |
| 2 | demo_55deg_person.mp4 | 55 | 3 | on | walking | True | 56 deg | 100% | 100% | 0.5 | 0.6 | 0.6 (27) | 8.2 | 117 | synthetic demo clip |
| 3 | demo_30deg_edges_person.mp4 | 30 | 3 | on | walking | False | 31 deg | 100% | 100% | 0.7 | 0.8 | 0.8 (46) | 8.0 | 121 | synthetic demo clip |

Mean time per stage (ms):

| Clip | monitor | detect | warp | clean | occlusion |
|---|---:|---:|---:|---:|---:|
| demo_30deg_markers.mp4 | 0.2 | 1.3 | 0.6 | 3.6 | 1.0 |
| demo_55deg_person.mp4 | 0.2 | 1.3 | 0.6 | 3.8 | 2.4 |
| demo_30deg_edges_person.mp4 | 0.2 | 2.3 | 0.6 | 3.1 | 1.9 |
