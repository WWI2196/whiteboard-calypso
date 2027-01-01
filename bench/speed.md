Machine: arm64 Darwin, Python 3.14.0

| Stage | C++ core (ms) | Pure Python (ms) | Speed-up |
|---|---:|---:|---:|
| Find board: edges (1080p) | 3.6 | 4.6 | 1.3x |
| Find board: markers + board model | 2.8 | 2.7 | 0.9x |
|   edge snapping (refine_quad) | 0.0 | 0.5 | 42.7x |
| Clean, scan (1600x1200) | 42.3 | 57.4 | 1.4x |
| Clean, colour (1600x1200) | 8.0 | 24.3 | 3.0x |
| Clean, dark mode | 7.9 | 26.3 | 3.3x |
|   ink gating (hysteresis) | 1.0 | 3.3 | 3.4x |
| Person removal (StableBoard sample) | 2.4 | 5.8 | 2.4x |
| Whole frame (markers, clean, person removal) | 19.3 | 19.2 | 1.0x |
|   translucent presenter | 1.2 | 1.2 | 1.0x |
| Whole frame, no markers (edges), person walking | 18.6 | 20.3 | 1.1x |
| Whole frame, far mode, no markers, person walking | 26.7 | 27.8 | 1.0x |
| Align and scan a 300 × 200 sheet (one update) | 19.1 | 19.7 | 1.0x |
