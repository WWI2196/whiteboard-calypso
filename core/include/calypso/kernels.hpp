// Per-frame Calypso kernels implemented in C++17.
//
// Kernels operate on row-major buffers without Python or OpenCV dependencies.
// The nanobind wrappers are in bindings.cpp.
//
// calypso/twins.py provides equivalent implementations for fallback use.
// The tests compare both implementations.
#pragma once

#include <cstdint>
#include <vector>

namespace calypso {

struct Point {
    double x, y;
};

// Board detection

// Return the fraction of samples along each side where the inside is at least
// `step` brighter than the outside. Sample `offset` pixels to either side of
// `quad`, whose four corners must be in cyclic order.
void side_support(const uint8_t* gray, int h, int w, const Point quad[4], double offset,
                  double step, int samples, float out[4]);

// Search up to `search` pixels along each side normal for the strongest increase
// in brightness from outside to inside. Fit the samples with Huber weights and
// intersect adjacent lines for the new corners. `gray` is a smoothed float image.
// On failure, return false and leave `out` untouched.
bool refine_quad(const float* gray, int h, int w, const Point quad[4], int search,
                 int samples, double min_step, Point out[4]);

// Robust line fit (iteratively reweighted total least squares with Huber weights).
// Returns the line as a point (x0, y0) and unit direction (vx, vy).
void fit_line_huber(const std::vector<Point>& pts, double c, int iterations, double line[4]);

// Ink enhancement

// Keep pixels with value >= lo when they belong to an 8-connected component
// with at least one pixel >= hi. Write 255 for retained pixels and 0 elsewhere.
void hysteresis(const uint8_t* values, int h, int w, uint8_t lo, uint8_t hi, uint8_t* out);

// Return ink coverage in [0, 255] as max(darkness, weighted chroma).
// Darkness is 255 - min(B, G, R). Chroma is max(B, G, R) - min(B, G, R).
// Apply sat_weight in 8.8 fixed point: (chroma * round(sat_weight * 256) + 128) >> 8.
// The chroma term retains bright ink such as yellow and orange.
void ink_alpha(const uint8_t* norm, int h, int w, float sat_weight, uint8_t* out);

enum class ComposeMode : int { Colour = 0, Mono = 1, Dark = 2 };

// Composite ink over a uniform board.
//   norm  : H×W×3 BGR with illumination removed (255 is bare board)
//   alpha : H×W ink coverage in [0, 255]
//   gate  : H×W soft mask of retained writing in [0, 255]
// Apply the tone curve to alpha and multiply by the soft gate for final coverage.
// Recover pigment by unmixing ink over white. Colour and mono modes use a white
// board. Dark mode uses light ink on a dark board.
void compose(const uint8_t* norm, const uint8_t* alpha, const uint8_t* gate, int h, int w,
             float t_floor, float t_full, float gamma, ComposeMode mode, uint8_t* out);

// Presenter occlusion (StableBoard)

// Per-pixel luminance range over `n` frames in an n×h×w grayscale stack.
void range_over_frames(const uint8_t* stack, int n, int h, int w, uint8_t* out);

// Update stationary cells from the cleaned board and return the number copied.
//   board/cleaned     : H×W×3 BGR at output resolution
//   board_raw/small   : h×w grayscale at motion detection resolution
//   ys, xs, ys_s, xs_s : cell boundaries at both resolutions
//   skip, objects     : gy×gx masks for excluded cells and broad changes
//   still             : gy×gx counts of consecutive stationary samples
// Copy a cell only when its mean absolute change exceeds diff_thresh and it
// is not skipped. Broad changes also require at least n_object stationary samples.
int stable_update(uint8_t* board, uint8_t* board_raw, const uint8_t* cleaned,
                  const uint8_t* small, int H, int W, int h, int w, const int* ys,
                  const int* xs, const int* ys_s, const int* xs_s, int gy, int gx,
                  const uint8_t* skip, const uint8_t* objects, const int32_t* still,
                  int n_object, double diff_thresh);

}  // namespace calypso
