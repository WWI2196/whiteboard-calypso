// Nanobind bindings for the Calypso C++ core.
//
// The bindings validate NumPy array shapes without copying inputs. They release
// the GIL during kernel calls so capture and the viewer can continue.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <stdexcept>
#include <vector>

#include "calypso/kernels.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <typename T, typename Dims>
using In = nb::ndarray<const T, Dims, nb::c_contig, nb::device::cpu>;
template <typename T, typename Dims>
using InOut = nb::ndarray<T, Dims, nb::c_contig, nb::device::cpu>;

template <typename T>
// Allocate an output array whose storage is released with the NumPy owner.
nb::ndarray<nb::numpy, T> new_array(std::initializer_list<size_t> shape) {
    size_t n = 1;
    for (size_t s : shape)
        n *= s;
    T* data = new T[n]();
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T>(data, shape, owner);
}

// Convert the four NumPy corners to C++ points.
void read_quad(const In<float, nb::shape<4, 2>>& q, calypso::Point out[4]) {
    for (int k = 0; k < 4; ++k)
        out[k] = {q(k, 0), q(k, 1)};
}

// Raise a Python exception for invalid arguments.
void require(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() =
        "Calypso C++ core: per-frame vision kernels (see calypso/twins.py for the Python twins).";
    m.attr("__version__") = "0.1.0";

    m.def(
        "side_support",
        [](In<uint8_t, nb::ndim<2>> gray, In<float, nb::shape<4, 2>> quad, double offset,
           double step, int samples) {
            calypso::Point q[4];
            read_quad(quad, q);
            auto out = new_array<float>({4});
            {
                nb::gil_scoped_release release;
                calypso::side_support(gray.data(), (int)gray.shape(0), (int)gray.shape(1), q,
                                      offset, step, samples, out.data());
            }
            return out;
        },
        "gray"_a, "quad"_a, "offset"_a, "step"_a, "samples"_a = 48,
        "Fraction of points on each quad side where the inside is brighter than the outside.");

    m.def(
        "refine_quad",
        [](In<float, nb::ndim<2>> gray, In<float, nb::shape<4, 2>> quad, int search, int samples,
           double min_step) -> nb::object {
            calypso::Point q[4], r[4];
            read_quad(quad, q);
            bool ok;
            {
                nb::gil_scoped_release release;
                ok = calypso::refine_quad(gray.data(), (int)gray.shape(0), (int)gray.shape(1), q,
                                          search, samples, min_step, r);
            }
            if (!ok)
                return nb::none();
            auto out = new_array<float>({4, 2});
            for (int k = 0; k < 4; ++k) {
                out.data()[2 * k] = (float)r[k].x;
                out.data()[2 * k + 1] = (float)r[k].y;
            }
            return nb::cast(out);
        },
        "gray"_a, "quad"_a, "search"_a = 8, "samples"_a = 60, "min_step"_a = 8.0,
        "Snap quad sides to the strongest edge nearby; None if the refinement is not trustworthy.");

    m.def(
        "fit_line_huber",
        [](In<double, nb::shape<-1, 2>> pts, double c, int iterations) {
            std::vector<calypso::Point> v(pts.shape(0));
            for (size_t i = 0; i < v.size(); ++i)
                v[i] = {pts(i, 0), pts(i, 1)};
            require(v.size() >= 2, "need at least 2 points");
            auto out = new_array<double>({4});
            calypso::fit_line_huber(v, c, iterations, out.data());
            return out;
        },
        "pts"_a, "c"_a = 1.0, "iterations"_a = 10, "Robust line fit: returns (x0, y0, vx, vy).");

    m.def(
        "hysteresis",
        [](In<uint8_t, nb::ndim<2>> values, int lo, int hi) {
            auto out = new_array<uint8_t>({values.shape(0), values.shape(1)});
            {
                nb::gil_scoped_release release;
                calypso::hysteresis(values.data(), (int)values.shape(0), (int)values.shape(1),
                                    (uint8_t)lo, (uint8_t)hi, out.data());
            }
            return out;
        },
        "values"_a, "lo"_a, "hi"_a,
        "Keep pixels >= lo that connect to a pixel >= hi (255/0 mask).");

    m.def(
        "ink_alpha",
        [](In<uint8_t, nb::ndim<3>> norm, float sat_weight) {
            require(norm.shape(2) == 3, "norm must be HxWx3");
            auto out = new_array<uint8_t>({norm.shape(0), norm.shape(1)});
            {
                nb::gil_scoped_release release;
                calypso::ink_alpha(norm.data(), (int)norm.shape(0), (int)norm.shape(1), sat_weight,
                                   out.data());
            }
            return out;
        },
        "norm"_a, "sat_weight"_a = 0.7f, "Ink coverage from darkness and colourfulness (0..255).");

    m.def(
        "compose",
        [](In<uint8_t, nb::ndim<3>> norm, In<uint8_t, nb::ndim<2>> alpha,
           In<uint8_t, nb::ndim<2>> gate, float t_floor, float t_full, float gamma, int mode) {
            const size_t h = norm.shape(0), w = norm.shape(1);
            require(norm.shape(2) == 3, "norm must be HxWx3");
            require(alpha.shape(0) == h && alpha.shape(1) == w, "alpha shape mismatch");
            require(gate.shape(0) == h && gate.shape(1) == w, "gate shape mismatch");
            require(mode >= 0 && mode <= 2, "mode must be 0 (colour), 1 (mono) or 2 (dark)");
            auto out = new_array<uint8_t>({h, w, 3});
            {
                nb::gil_scoped_release release;
                calypso::compose(norm.data(), alpha.data(), gate.data(), (int)h, (int)w, t_floor,
                                 t_full, gamma, static_cast<calypso::ComposeMode>(mode),
                                 out.data());
            }
            return out;
        },
        "norm"_a, "alpha"_a, "gate"_a, "t_floor"_a, "t_full"_a, "gamma"_a, "mode"_a = 0,
        "Compose the cleaned board from normalised colour, ink coverage and the ink gate.");

    m.def(
        "range_over_frames",
        [](In<uint8_t, nb::ndim<3>> stack) {
            const size_t n = stack.shape(0), h = stack.shape(1), w = stack.shape(2);
            auto out = new_array<uint8_t>({h, w});
            {
                nb::gil_scoped_release release;
                calypso::range_over_frames(stack.data(), (int)n, (int)h, (int)w, out.data());
            }
            return out;
        },
        "stack"_a, "Per-pixel max - min over a stack of grey frames.");

    m.def(
        "stable_update",
        [](InOut<uint8_t, nb::ndim<3>> board, InOut<uint8_t, nb::ndim<2>> board_raw,
           In<uint8_t, nb::ndim<3>> cleaned, In<uint8_t, nb::ndim<2>> small,
           In<int32_t, nb::ndim<1>> ys, In<int32_t, nb::ndim<1>> xs, In<int32_t, nb::ndim<1>> ys_s,
           In<int32_t, nb::ndim<1>> xs_s, In<uint8_t, nb::ndim<2>> skip,
           In<uint8_t, nb::ndim<2>> objects, In<int32_t, nb::ndim<2>> still, int n_object,
           double diff_thresh) {
            const int H = (int)board.shape(0), W = (int)board.shape(1);
            const int h = (int)board_raw.shape(0), w = (int)board_raw.shape(1);
            const int gy = (int)skip.shape(0), gx = (int)skip.shape(1);
            require(board.shape(2) == 3 && cleaned.shape(2) == 3, "boards must be HxWx3");
            require((int)cleaned.shape(0) == H && (int)cleaned.shape(1) == W,
                    "cleaned shape mismatch");
            require((int)small.shape(0) == h && (int)small.shape(1) == w, "small shape mismatch");
            require((int)ys.shape(0) == gy + 1 && (int)xs.shape(0) == gx + 1,
                    "cell bounds mismatch");
            require((int)ys_s.shape(0) == gy + 1 && (int)xs_s.shape(0) == gx + 1,
                    "cell bounds mismatch");
            require((int)objects.shape(0) == gy && (int)objects.shape(1) == gx,
                    "objects shape mismatch");
            require((int)still.shape(0) == gy && (int)still.shape(1) == gx, "still shape mismatch");
            require(ys.data()[gy] <= H && xs.data()[gx] <= W && ys_s.data()[gy] <= h &&
                        xs_s.data()[gx] <= w,
                    "cell bounds outside the image");
            int copied;
            {
                nb::gil_scoped_release release;
                copied = calypso::stable_update(
                    board.data(), board_raw.data(), cleaned.data(), small.data(), H, W, h, w,
                    ys.data(), xs.data(), ys_s.data(), xs_s.data(), gy, gx, skip.data(),
                    objects.data(), still.data(), n_object, diff_thresh);
            }
            return copied;
        },
        "board"_a, "board_raw"_a, "cleaned"_a, "small"_a, "ys"_a, "xs"_a, "ys_s"_a, "xs_s"_a,
        "skip"_a, "objects"_a, "still"_a, "n_object"_a, "diff_thresh"_a,
        "Copy still grid cells of the new cleaned board into the kept board (in place).");
}
