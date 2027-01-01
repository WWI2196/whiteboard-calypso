// Kernel contracts are defined in include/calypso/kernels.hpp.
// Equivalent Python implementations are in calypso/twins.py.
#include "calypso/kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace calypso {

namespace {

inline double clamp01(double v) {
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}
inline float clamp01f(float v) {
    return v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
}

// numpy.linspace(start, stop, num)[k], including numpy's exact final value.
inline double linspace_at(double start, double stop, int num, int k) {
    if (num == 1)
        return start;
    if (k == num - 1)
        return stop;
    const double step = (stop - start) / (num - 1);
    return k * step + start;
}

// Inward unit normal of side a->b, given the quad centre.
inline Point inward_normal(const Point& a, const Point& b, const Point& centre, bool unit_first) {
    double dx = b.x - a.x, dy = b.y - a.y;
    double nx, ny;
    if (unit_first) {  // d = (b - a) / (|b - a| + 1e-6); n = (-d.y, d.x)
        const double len = std::sqrt(dx * dx + dy * dy) + 1e-6;
        dx /= len;
        dy /= len;
        nx = -dy;
        ny = dx;
    } else {  // n = (-(b - a).y, (b - a).x); n /= |n| + 1e-6
        nx = -dy;
        ny = dx;
        const double len = std::sqrt(nx * nx + ny * ny) + 1e-6;
        nx /= len;
        ny /= len;
    }
    const double mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    if ((centre.x - mx) * nx + (centre.y - my) * ny < 0) {
        nx = -nx;
        ny = -ny;
    }
    return {nx, ny};
}

// Partition rows among worker threads. The Python caller releases the GIL
// while the kernel runs so capture and viewer threads can continue.
template <class F>
void parallel_rows(int rows, F&& f, int min_rows_per_thread = 48) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int n = static_cast<int>(std::min<unsigned>(
        std::min(hw, 8u), static_cast<unsigned>(std::max(1, rows / min_rows_per_thread))));
    if (n <= 1) {
        f(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    const int chunk = (rows + n - 1) / n;
    for (int i = 1; i < n; ++i) {
        const int a = i * chunk, b = std::min(rows, a + chunk);
        if (a < b)
            pool.emplace_back([&f, a, b] { f(a, b); });
    }
    f(0, std::min(rows, chunk));
    for (auto& t : pool)
        t.join();
}

inline Point centre_of(const Point q[4]) {
    return {(q[0].x + q[1].x + q[2].x + q[3].x) / 4.0, (q[0].y + q[1].y + q[2].y + q[3].y) / 4.0};
}

}  // namespace

// Estimate side support by comparing brightness just inside and outside the quadrilateral.
void side_support(const uint8_t* gray, int h, int w, const Point quad[4], double offset,
                  double step, int samples, float out[4]) {
    const Point c = centre_of(quad);
    for (int i = 0; i < 4; ++i) {
        const Point a = quad[i], b = quad[(i + 1) % 4];
        const Point n = inward_normal(a, b, c, /*unit_first=*/false);
        int hits = 0;
        for (int k = 0; k < samples; ++k) {
            const double t = linspace_at(0.05, 0.95, samples, k);
            const double px = a.x + (b.x - a.x) * t, py = a.y + (b.y - a.y) * t;
            const double ix = px + n.x * offset, iy = py + n.y * offset;
            const double ox = px - n.x * offset, oy = py - n.y * offset;
            if (ix < 0 || iy < 0 || ix >= w || iy >= h || ox < 0 || oy < 0 || ox >= w || oy >= h)
                continue;
            const float vi = gray[static_cast<int>(iy) * w + static_cast<int>(ix)];
            const float vo = gray[static_cast<int>(oy) * w + static_cast<int>(ox)];
            if (vi - vo >= step)
                ++hits;
        }
        out[i] = static_cast<float>(hits) / static_cast<float>(samples);
    }
}

// Start with equal weights, then refit using Huber weights to reduce the
// influence of samples far from the line.
void fit_line_huber(const std::vector<Point>& pts, double c, int iterations, double line[4]) {
    const size_t n = pts.size();
    std::vector<double> wgt(n, 1.0);
    double mx = 0, my = 0, vx = 1, vy = 0;
    for (int it = 0; it <= iterations; ++it) {
        double sw = 0, sx = 0, sy = 0;
        for (size_t i = 0; i < n; ++i) {
            sw += wgt[i];
            sx += wgt[i] * pts[i].x;
            sy += wgt[i] * pts[i].y;
        }
        mx = sx / sw;
        my = sy / sw;
        double sxx = 0, syy = 0, sxy = 0;
        for (size_t i = 0; i < n; ++i) {
            const double dx = pts[i].x - mx, dy = pts[i].y - my;
            sxx += wgt[i] * dx * dx;
            syy += wgt[i] * dy * dy;
            sxy += wgt[i] * dx * dy;
        }
        // Principal direction of the weighted scatter (total least squares).
        const double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
        vx = std::cos(theta);
        vy = std::sin(theta);
        if (it == iterations)
            break;
        for (size_t i = 0; i < n; ++i) {
            const double r = std::fabs(-(pts[i].x - mx) * vy + (pts[i].y - my) * vx);
            wgt[i] =
                r <= c ? 1.0 : c / r;  // Huber weight decreases with distance beyond the cutoff
        }
    }
    line[0] = mx;
    line[1] = my;
    line[2] = vx;
    line[3] = vy;
}

// Find the steepest luminance transitions along each side normal. Fit a line
// to each side and intersect adjacent lines to refine the corners.
bool refine_quad(const float* gray, int h, int w, const Point quad[4], int search, int samples,
                 double min_step, Point out[4]) {
    const Point c = centre_of(quad);
    const int L = 2 * search + 1;
    std::vector<float> prof(L);
    std::vector<double> ppx(L), ppy(L);
    double lines[4][3];
    for (int i = 0; i < 4; ++i) {
        const Point a = quad[i], b = quad[(i + 1) % 4];
        const Point n = inward_normal(a, b, c, /*unit_first=*/true);
        std::vector<Point> pts;
        pts.reserve(samples);
        for (int k = 0; k < samples; ++k) {
            const double t = linspace_at(0.1, 0.9, samples, k);
            const double px = a.x + (b.x - a.x) * t, py = a.y + (b.y - a.y) * t;
            bool inside = true;
            for (int j = 0; j < L && inside; ++j) {
                const double o = static_cast<double>(j - search);
                ppx[j] = px + o * n.x;
                ppy[j] = py + o * n.y;
                const double xi = std::nearbyint(ppx[j]), yi = std::nearbyint(ppy[j]);
                if (xi < 0 || yi < 0 || xi >= w || yi >= h) {
                    inside = false;
                    break;
                }
                prof[j] = gray[static_cast<int>(yi) * w + static_cast<int>(xi)];
            }
            if (!inside)
                continue;
            // Profile runs from outside (j = 0) to inside (j = L - 1): inside minus outside.
            int best = 0;
            float best_step = prof[2] - prof[0];
            for (int j = 1; j < L - 2; ++j) {
                const float s = prof[j + 2] - prof[j];
                if (s > best_step) {
                    best_step = s;
                    best = j;
                }
            }
            if (best_step > min_step)
                pts.push_back({ppx[best + 1], ppy[best + 1]});
        }
        if (static_cast<int>(pts.size()) < samples / 4)
            return false;
        double ln[4];
        fit_line_huber(pts, 1.0, 10, ln);
        // Homogeneous line through (x0, y0) with direction (vx, vy).
        lines[i][0] = -ln[3];
        lines[i][1] = ln[2];
        lines[i][2] = ln[0] * ln[3] - ln[1] * ln[2];
    }
    Point res[4];
    for (int k = 0; k < 4; ++k) {
        const double* l1 = lines[(k + 3) % 4];
        const double* l2 = lines[k];
        const double px = l1[1] * l2[2] - l1[2] * l2[1];
        const double py = l1[2] * l2[0] - l1[0] * l2[2];
        // Intersect homogeneous lines with a cross product, then normalise by z.
        const double pz = l1[0] * l2[1] - l1[1] * l2[0];
        if (std::fabs(pz) < 1e-9)
            return false;
        res[k] = {px / pz, py / pz};
    }
    for (int k = 0; k < 4; ++k) {
        const double dx = res[k].x - quad[k].x, dy = res[k].y - quad[k].y;
        if (std::sqrt(dx * dx + dy * dy) > 4.0 * search)
            return false;  // Reject a corner that moved beyond the refinement limit
    }
    for (int k = 0; k < 4; ++k)
        out[k] = res[k];
    return true;
}

// Use hysteresis to retain weak ink connected to strong ink, as in Canny edge detection.
void hysteresis(const uint8_t* values, int h, int w, uint8_t lo, uint8_t hi, uint8_t* out) {
    const size_t N = static_cast<size_t>(h) * w;
    std::memset(out, 0, N);
    std::vector<int> stack;
    stack.reserve(4096);
    for (size_t s = 0; s < N; ++s) {
        if (values[s] < hi || out[s])
            continue;
        out[s] = 255;
        stack.push_back(static_cast<int>(s));
        while (!stack.empty()) {
            const int p = stack.back();
            stack.pop_back();
            const int y = p / w, x = p % w;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= h)
                    continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx;
                    if (xx < 0 || xx >= w || (dx == 0 && dy == 0))
                        continue;
                    const int q = yy * w + xx;
                    if (!out[q] && values[q] >= lo) {
                        out[q] = 255;
                        stack.push_back(q);
                    }
                }
            }
        }
    }
}

// Estimate ink coverage from darkness and chroma. Bright pigments can have
// strong chroma with little effect on luminance.
void ink_alpha(const uint8_t* norm, int h, int w, float sat_weight, uint8_t* out) {
    // Use branch-free fixed-point arithmetic so the compiler can vectorise the loop.
    // A lookup table made this kernel six times slower in profiling.
    const int K = static_cast<int>(std::floor(sat_weight * 256.0f + 0.5f));
    parallel_rows(h, [&](int y0, int y1) {
        const size_t p0 = static_cast<size_t>(y0) * w, p1 = static_cast<size_t>(y1) * w;
        for (size_t p = p0; p < p1; ++p) {
            const int b = norm[3 * p], g = norm[3 * p + 1], r = norm[3 * p + 2];
            int mn = b < g ? b : g;
            mn = mn < r ? mn : r;
            int mx = b > g ? b : g;
            mx = mx > r ? mx : r;
            const int dark = 255 - mn;
            int colourful = ((mx - mn) * K + 128) >> 8;
            colourful = colourful > 255 ? 255 : colourful;
            out[p] = static_cast<uint8_t>(dark > colourful ? dark : colourful);
        }
    });
}

// Composite recovered pigment on the board background.
void compose(const uint8_t* norm, const uint8_t* alpha, const uint8_t* gate, int h, int w,
             float t_floor, float t_full, float gamma, ComposeMode mode, uint8_t* out) {
    const float span = std::max(t_full - t_floor, 1e-4f);
    const float dark_bg = 0.10f;
    // Precompute tone and colour unmixing per frame to avoid per-pixel pow calls.
    float tone_lut[256];
    for (int a8 = 0; a8 < 256; ++a8) {
        const float a = a8 / 255.0f;
        tone_lut[a8] = std::pow(clamp01f((a - t_floor) / span), gamma);
    }
    std::vector<float> ink_lut(256 * 256);
    if (mode != ComposeMode::Mono) {
        for (int a8 = 0; a8 < 256; ++a8) {
            const float am = std::max(a8 / 255.0f, 1e-3f);
            for (int v = 0; v < 256; ++v)
                ink_lut[a8 * 256 + v] = clamp01f(1.0f - (1.0f - v / 255.0f) / am);
        }
    }
    const uint8_t blank = mode == ComposeMode::Dark
                              ? static_cast<uint8_t>(clamp01f(dark_bg) * 255.0f + 0.5f)
                              : static_cast<uint8_t>(255);
    parallel_rows(h, [&](int y0, int y1) {
        for (size_t p = static_cast<size_t>(y0) * w; p < static_cast<size_t>(y1) * w; ++p) {
            uint8_t* o = out + 3 * p;
            const float cov = tone_lut[alpha[p]] * (gate[p] / 255.0f);
            if (cov == 0.0f) {  // Use the exact board colour at zero ink coverage
                o[0] = o[1] = o[2] = blank;
                continue;
            }
            const uint8_t* n = norm + 3 * p;
            float res[3];
            if (mode == ComposeMode::Mono) {
                res[0] = res[1] = res[2] = 1.0f - cov;
            } else {
                const float* row = &ink_lut[alpha[p] * 256];
                const float ink[3] = {row[n[0]], row[n[1]], row[n[2]]};
                if (mode == ComposeMode::Colour) {
                    for (int ch = 0; ch < 3; ++ch)
                        res[ch] = 1.0f - cov * (1.0f - ink[ch]);
                } else {  // In dark mode, map black ink to light grey
                    const float mx = std::max(ink[0], std::max(ink[1], ink[2]));
                    const float mn = std::min(ink[0], std::min(ink[1], ink[2]));
                    float light[3];
                    if (mx - mn < 0.25f) {
                        light[0] = light[1] = light[2] = 0.92f;
                    } else {
                        const float m = std::max(mx, 1e-3f);
                        for (int ch = 0; ch < 3; ++ch)
                            light[ch] = ink[ch] / m;
                    }
                    for (int ch = 0; ch < 3; ++ch)
                        res[ch] = dark_bg * (1.0f - cov) + light[ch] * cov;
                }
            }
            for (int ch = 0; ch < 3; ++ch)
                o[ch] = static_cast<uint8_t>(clamp01f(res[ch]) * 255.0f + 0.5f);
        }
    });
}

// Use the per-pixel luminance range across recent frames as a motion signal.
void range_over_frames(const uint8_t* stack, int n, int h, int w, uint8_t* out) {
    const size_t N = static_cast<size_t>(h) * w;
    for (size_t p = 0; p < N; ++p) {
        uint8_t lo = 255, hi = 0;
        for (int f = 0; f < n; ++f) {
            const uint8_t v = stack[f * N + p];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        out[p] = static_cast<uint8_t>(hi - lo);
    }
}

// Update stationary, unoccluded cells and return the number copied.
int stable_update(uint8_t* board, uint8_t* board_raw, const uint8_t* cleaned, const uint8_t* small,
                  int H, int W, int h, int w, const int* ys, const int* xs, const int* ys_s,
                  const int* xs_s, int gy, int gx, const uint8_t* skip, const uint8_t* objects,
                  const int32_t* still, int n_object, double diff_thresh) {
    (void)H;
    (void)h;
    std::atomic<int> copied{0};
    parallel_rows(
        gy,
        [&](int j0, int j1) {
            for (int j = j0; j < j1; ++j) {
                for (int i = 0; i < gx; ++i) {
                    const int cell = j * gx + i;
                    if (skip[cell])
                        continue;
                    const int y0 = ys[j], y1 = ys[j + 1], x0 = xs[i], x1 = xs[i + 1];
                    if (y1 <= y0 || x1 <= x0)
                        continue;
                    // Sum of absolute differences in integers, so the compiler vectorises it.
                    uint64_t sum = 0;
                    const int n = (x1 - x0) * 3;
                    for (int y = y0; y < y1; ++y) {
                        const uint8_t* a = cleaned + (static_cast<size_t>(y) * W + x0) * 3;
                        const uint8_t* b = board + (static_cast<size_t>(y) * W + x0) * 3;
                        uint32_t rs = 0;
                        for (int k = 0; k < n; ++k) {
                            const int d = static_cast<int>(a[k]) - static_cast<int>(b[k]);
                            rs += static_cast<uint32_t>(d < 0 ? -d : d);
                        }
                        sum += rs;
                    }
                    const double mean =
                        static_cast<double>(sum) / (static_cast<double>(y1 - y0) * n);
                    if (mean <= diff_thresh)
                        continue;  // Ignore differences below the update threshold
                    if (objects[cell] && still[cell] < n_object)
                        continue;  // Require broad changes to stay still longer
                    for (int y = y0; y < y1; ++y) {
                        const size_t off = (static_cast<size_t>(y) * W + x0) * 3;
                        std::memcpy(board + off, cleaned + off, static_cast<size_t>(n));
                    }
                    for (int y = ys_s[j]; y < ys_s[j + 1]; ++y) {
                        const size_t off = static_cast<size_t>(y) * w + xs_s[i];
                        std::memcpy(board_raw + off, small + off,
                                    static_cast<size_t>(xs_s[i + 1] - xs_s[i]));
                    }
                    copied.fetch_add(1, std::memory_order_relaxed);
                }
            }
        },
        /*min_rows_per_thread=*/2);
    return copied.load();
}

}  // namespace calypso
