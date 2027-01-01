Machine: arm64 Darwin, Python 3.14.0. Mean ms per frame over 150 frames, person walking; worst = slowest frame.

| Case | Backend | monitor | detect | warp | clean | occlusion | total | worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| markers | C++ | 0.3 | 4.0 | 0.7 | 11.2 | 3.4 | 20.1 | 63.6 |
| markers | Python | 0.3 | 4.1 | 0.7 | 11.3 | 3.8 | 20.9 | 67.3 |
| edges | C++ | 0.3 | 5.6 | 0.6 | 9.3 | 2.9 | 19.5 | 56.2 |
| edges | Python | 0.3 | 6.8 | 0.5 | 9.2 | 3.3 | 21.1 | 60.3 |
| far | C++ | 0.3 | 10.7 | 0.6 | 10.1 | 2.9 | 25.5 | 70.4 |
| far | Python | 0.3 | 11.9 | 0.5 | 9.7 | 3.2 | 26.6 | 76.4 |
