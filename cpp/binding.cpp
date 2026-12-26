/*
 * Python binding: converts NumPy arrays to and from the engine and releases
 * the GIL around it. All behavior lives in engine.hpp, which every other host
 * shares, so nothing here decides anything about labels or graphs.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <optional>

#include "engine.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
using namespace ncolor_cpp;

namespace {

// Resolve a user-supplied n_threads value into a concrete positive int.
//
//   -1 / 0 / negative          ->  _smt.auto_threads()  (cached calibration)
//   0 < x < 1                  ->  round(x * os.cpu_count()), min 1
//   x >= 1                     ->  round(x), exact
//
// 1 always means one thread, never 100% of cores. A double because
// ``py::object`` constructors break import on macOS arm64 with pybind11 3.0.4.
int resolve_threads(double v) {
    if (!std::isfinite(v))
        throw std::invalid_argument("n_threads must be finite");
    if (v <= 0.0) {
        return py::module_::import("ncolor._backend._smt").attr("auto_threads")().cast<int>();
    }
    if (v < 1.0) {
        py::object count = py::module_::import("os").attr("cpu_count")();
        const long ncpu = count.is_none() ? 1 : std::max<long>(1, count.cast<long>());
        v *= static_cast<double>(ncpu);
    }
    const double rounded = std::max(1.0, std::round(v));
    if (rounded > std::numeric_limits<int>::max())
        throw std::overflow_error("n_threads exceeds integer capacity");
    return static_cast<int>(rounded);
}

// ---- Arrays in -----------------------------------------------------------

// A contiguous view of any numeric array. The holder keeps the memory alive,
// so the view can be read with the GIL released.
struct Input {
    py::array array;
    ArrayView view;

    Input(py::handle obj, const char* name) : array(py::array::ensure(obj, py::array::c_style)) {
        if (!array) throw std::invalid_argument(std::string(name) + ": expected an array");
        char kind = array.dtype().kind();
        const char order = array.dtype().byteorder();
        py::ssize_t size = array.itemsize();
        const bool odd_float = kind == 'f' && size != 4 && size != 8;
        if (odd_float || ((order == '<' || order == '>') && std::strchr("iuf", kind))) {
            // Half and extended floats, and the other byte order.
            py::object native = odd_float ? py::object(py::str("f8")) : array.dtype().attr("newbyteorder")("=");
            array = array.attr("astype")(native).cast<py::array>();
            size = array.itemsize();
        }
        view.data = array.data();
        view.shape.assign(array.shape(), array.shape() + array.ndim());
        const int log2 = size == 1 ? 0 : size == 2 ? 1 : size == 4 ? 2 : size == 8 ? 3 : -1;
        if (kind == 'b') kind = 'u';
        if (log2 >= 0 && kind == 'u') view.dtype = static_cast<DType>(static_cast<int>(DType::U8) + log2);
        else if (log2 >= 0 && kind == 'i') view.dtype = static_cast<DType>(static_cast<int>(DType::I8) + log2);
        else if (log2 >= 2 && kind == 'f') view.dtype = size == 4 ? DType::F32 : DType::F64;
        else throw std::invalid_argument(std::string(name) + ": unsupported dtype '" +
            py::str(array.dtype()).cast<std::string>() + "' (need bool, uint8/16/32/64, int8/16/32/64, "
            "or a real floating type)");
    }
};

std::string shape_text(const py::array& a) {
    return py::str(py::tuple(a.attr("shape"))).cast<std::string>();
}

// An (M, 2) list of whole numbers, or None.
struct Edges {
    std::vector<int32_t> converted;
    py::array array;
    EdgeList list;

    Edges(const py::object& obj, const char* name, const char* expected) {
        if (obj.is_none()) return;
        Input in(obj, name);
        array = in.array;
        if (array.ndim() != 2 || array.shape(1) != 2)
            throw std::invalid_argument(std::string(name) + " must be an " + expected + "; got shape " + shape_text(array));
        if (array.size() > INT32_MAX)
            throw std::overflow_error(std::string(name) + " exceeds int32 capacity");
        list = {in.view.as<int32_t>(), static_cast<int32_t>(array.shape(0)), true};
        if (in.view.dtype != DType::I32) {
            converted.resize(static_cast<size_t>(array.size()));
            copy_to_int32(in.view, converted.data(), name, /*integer_only=*/true);
            list.data = converted.data();
        }
    }
};

// A one-dimensional integer array for the graph utilities.
struct Ints {
    std::vector<int32_t> converted;
    py::array array;
    const int32_t* data = nullptr;
    int64_t size = 0;

    Ints(const py::object& obj, const char* name) {
        py::array given = py::array::ensure(obj, py::array::c_style);
        if (!given || given.ndim() != 1)
            throw std::invalid_argument(std::string(name) + " must be one-dimensional");
        size = given.size();
        if (size > INT32_MAX) throw std::overflow_error(std::string(name) + " exceeds int32 capacity");
        if (size == 0) return;   // an empty list has no useful dtype
        Input in(given, name);
        array = in.array;
        data = in.view.as<int32_t>();
        if (in.view.dtype != DType::I32) {
            converted.resize(static_cast<size_t>(size));
            copy_to_int32(in.view, converted.data(), name, /*integer_only=*/true, /*allow_float=*/false);
            data = converted.data();
        }
    }
};

// None, one axis number, or a sequence of them.
AxisChoice::List axis_list(const py::object& obj, const char* name) {
    AxisChoice::List list;
    if (obj.is_none()) return list;
    list.given = true;
    const auto add = [&](py::handle value) {
        // Clips a huge number, which the engine then finds out of range.
        const py::ssize_t axis = PyNumber_AsSsize_t(value.ptr(), nullptr);
        const bool whole = !(axis == -1 && PyErr_Occurred());
        PyErr_Clear();
        if (whole) list.axes.push_back(axis);
        return whole;
    };
    if (add(obj)) return list;
    const auto refuse = [&] { throw py::type_error(std::string(name) + " must be an int or a sequence of ints"); };
    if (!py::isinstance<py::iterable>(obj)) refuse();
    for (py::handle item : obj) if (!add(item)) refuse();
    return list;
}

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;

Doubles palette_array(const py::object& obj, int n_colors) {
    if (obj.is_none()) return Doubles();
    Doubles values = Doubles::ensure(obj);
    if (!values || values.ndim() != 2 || values.shape(0) != n_colors + 1 || values.shape(1) != n_colors + 1)
        throw std::invalid_argument("de_table must have shape (n+1, n+1)");
    return values;
}

// ---- Arrays out ----------------------------------------------------------

template <typename T>
py::array_t<T> array_like(const std::vector<int64_t>& shape) {
    return py::array_t<T>(std::vector<py::ssize_t>(shape.begin(), shape.end()));
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& values, std::vector<py::ssize_t> shape = {}) {
    if (shape.empty()) shape = {static_cast<py::ssize_t>(values.size())};
    py::array_t<T> out(shape);
    if (!values.empty()) std::memcpy(out.mutable_data(), values.data(), values.size() * sizeof(T));
    return out;
}

py::array_t<int32_t> to_array(const std::vector<std::pair<int32_t, int32_t>>& pairs) {
    py::array_t<int32_t> out({static_cast<py::ssize_t>(pairs.size()), py::ssize_t{2}});
    int32_t* dst = out.mutable_data();
    for (const auto& pair : pairs) { *dst++ = pair.first; *dst++ = pair.second; }
    return out;
}

// The caller's uint8 buffer, checked, or a new one. It is never copied: a
// silent copy would defeat the purpose of ``out=``.
py::array_t<uint8_t> output_image(const py::object& given, const std::vector<int64_t>& shape) {
    if (given.is_none()) return array_like<uint8_t>(shape);
    const py::array view = py::cast<py::array>(given);
    if (view.dtype().kind() != 'u' || view.itemsize() != 1)
        throw std::invalid_argument("out buffer must be uint8");
    auto out = py::cast<py::array_t<uint8_t>>(given);
    if (!out.writeable()) throw std::invalid_argument("out buffer must be writable");
    if (!std::equal(shape.begin(), shape.end(), out.shape(), out.shape() + out.ndim()))
        throw std::invalid_argument("out buffer shape does not match input");
    if (!(out.flags() & py::array::c_style))
        throw std::invalid_argument("out buffer must be C-contiguous");
    return out;
}

// ---- Label-image tools ---------------------------------------------------

template <typename Run>
py::tuple components(const py::object& image, Run run) {
    Input in(image, "cc_label");
    auto out = array_like<int32_t>(in.view.shape);
    int32_t* dst = out.mutable_data();
    int32_t count;
    { py::gil_scoped_release nogil; count = run(in.view, dst); }
    return py::make_tuple(out, count);
}

template <typename Run>
py::tuple components_by_label(const py::object& image, Run run) {
    std::vector<int32_t> sources;
    const py::tuple found = components(image, [&](const ArrayView& in, int32_t* dst) { return run(in, dst, sources); });
    return py::make_tuple(found[0], found[1], to_array(sources));
}

template <typename Run>
py::dict properties(const py::object& labels, Run run) {
    Input in(labels, "regionprops");
    RegionProps p;
    { py::gil_scoped_release nogil; p = run(in.view); }
    const std::vector<py::ssize_t> table = {p.n_labels, p.ndim};
    return py::dict("area"_a = to_array(p.area), "bbox_min"_a = to_array(p.bbox_min, table),
                    "bbox_max"_a = to_array(p.bbox_max, table), "centroid"_a = to_array(p.centroid, table));
}

template <typename Run>
py::array_t<bool> cleaned_mask(const py::object& mask, Run run) {
    Input in(mask, "delete_spurs");
    auto out = array_like<bool>(in.view.shape);
    bool* dst = out.mutable_data();
    { py::gil_scoped_release nogil; run(in.view, dst); }
    return out;
}

// Copies first: the kernels work in place and keep the input's dtype.
template <typename Run>
py::tuple cleaned_labels(const py::object& labels, Run run) {
    Input in(labels, "delete_spurs_labels");
    py::array out(in.array.dtype(), std::vector<py::ssize_t>(in.view.shape.begin(), in.view.shape.end()));
    void* dst = out.mutable_data();
    if (out.nbytes()) std::memcpy(dst, in.view.data, static_cast<size_t>(out.nbytes()));
    int64_t removed;
    { py::gil_scoped_release nogil; removed = run(dst, in.view); }
    return py::make_tuple(out, removed);
}

// None, or any Python or NumPy number.
FormatOptions::Marker marker(const py::object& value) {
    FormatOptions::Marker m;
    if (value.is_none()) return m;
    m.given = true;
    const double approximate = PyFloat_AsDouble(value.ptr());
    PyErr_Clear();   // an integer too large for a double is handled below
    m.exact = std::isfinite(approximate);
    if (!m.exact) return m;
    const py::int_ whole(value);
    int overflow = 0;
    if (!whole.equal(value)) m.exact = false;
    else if ((m.value = PyLong_AsLongLongAndOverflow(whole.ptr(), &overflow)), overflow) {
        const unsigned long long wide = overflow > 0 ? PyLong_AsUnsignedLongLong(whole.ptr()) : 0;
        m.exact = overflow > 0 && !PyErr_Occurred();
        PyErr_Clear();
        m.is_unsigned = true;
        m.value = static_cast<int64_t>(wide);
    }
    return m;
}

int objective(const py::object& v) {
    return py::isinstance<py::str>(v) ? parse_weight_objective(v.cast<std::string>()) : py::int_(v).cast<int>();
}
int reducer(const py::object& v) {
    return py::isinstance<py::str>(v) ? parse_weight_mode(v.cast<std::string>()) : py::int_(v).cast<int>();
}

CsrView csr(const Ints& indptr, const Ints& indices) {
    return {indptr.data, indptr.size, indices.data, indices.size};
}

}  // namespace

PYBIND11_MODULE(_impl, m) {
    m.doc() = "ncolor C++ engine. The public Python API in ncolor.color, ncolor.format, "
              "and ncolor.expand wraps the classes exposed here.";

    py::class_<ExpandEngine>(m, "ExpandEngine",
        "Label-image tools on one persistent thread pool: expansion,\n"
        "compaction, connected components, region properties, distances,\n"
        "and spur cleanup. Buffers are reused across calls.")
        .def(py::init([](double n_threads, int group) {
                 return std::make_unique<ExpandEngine>(resolve_threads(n_threads), group);
             }), "n_threads"_a = -1.0, "pool_group"_a = 0)
        .def_property_readonly("n_threads", &ExpandEngine::n_threads)
        .def("connected_components", [](ExpandEngine& e, const py::object& mask, std::optional<int> conn) {
                 return components(mask, [&](const ArrayView& in, int32_t* out) {
                     return e.connected_components(in, out, conn.value_or(DEFAULT_CONN)); });
             }, "mask"_a, "conn"_a = py::none())
        .def("components_per_label", [](ExpandEngine& e, const py::object& labels, std::optional<int> conn) {
                 return components_by_label(labels, [&](const ArrayView& in, int32_t* out, std::vector<int32_t>& sources) {
                     return e.components_per_label(in, out, conn.value_or(DEFAULT_CONN), sources); });
             }, "labels"_a, "conn"_a = py::none())
        .def("split_labels", [](ExpandEngine& e, const py::object& labels, bool wrap) {
                 std::vector<int64_t> sources;
                 const py::tuple found = components(labels, [&](const ArrayView& in, int32_t* out) {
                     return e.split_labels(in, out, wrap, sources); });
                 return py::make_tuple(found[0], to_array(sources));
             }, "labels"_a, "wrap"_a = false)
        .def("regionprops", [](ExpandEngine& e, const py::object& labels, int n_labels) {
                 return properties(labels, [&](const ArrayView& in) { return e.regionprops(in, n_labels); });
             }, "labels"_a, "n_labels"_a = 0,
             "As the module-level regionprops, scanned on this engine's\n"
             "workers. Results are identical for any worker count.")
        .def("delete_spurs", [](ExpandEngine& e, const py::object& mask, int hole_threshold, int conn_kind,
                                int threshold, int max_iter) {
                 return cleaned_mask(mask, [&](const ArrayView& in, bool* out) {
                     e.delete_spurs(in, out, hole_threshold, conn_kind, threshold, max_iter); });
             }, "mask"_a, "hole_threshold"_a = 5, "conn_kind"_a = 1, "threshold"_a = -1, "max_iter"_a = -1,
             "As the module-level delete_spurs, on this engine's workers.\n"
             "Results are identical for any worker count.")
        .def("delete_spurs_labels", [](ExpandEngine& e, const py::object& labels, int threshold, int max_iters,
                                       bool remove_thin) {
                 return cleaned_labels(labels, [&](void* data, const ArrayView& in) {
                     return e.delete_spurs_labels(data, in.dtype, in.shape, threshold, max_iters, remove_thin); });
             }, "labels"_a, "threshold"_a = 1, "max_iters"_a = 20, "remove_thin"_a = false)
        .def("remove_spurs", [](ExpandEngine& e, const py::object& image, const std::string& kind, const std::string& mode,
                                int hole_threshold, std::optional<int> threshold, int max_iter,
                                std::optional<int> max_iters, bool remove_thin) -> py::object {
                 Input in(image, "delete_spurs");
                 const SpurPlan plan = plan_spurs(in.view, {kind, mode, hole_threshold,
                     threshold.value_or(SpurOptions::UNSET), max_iter,
                     max_iters.value_or(SpurOptions::UNSET), remove_thin});
                 if (plan.binary) return cleaned_mask(in.array, [&](const ArrayView& view, bool* out) {
                     e.delete_spurs(view, out, plan); });
                 auto out = array_like<int32_t>(in.view.shape);
                 int32_t* dst = out.mutable_data();
                 int64_t removed;
                 { py::gil_scoped_release nogil; removed = e.delete_spurs(in.view, dst, plan); }
                 return py::make_tuple(out, removed);
             }, "image"_a, "kind"_a, "mode"_a, "hole_threshold"_a, "threshold"_a, "max_iter"_a,
             "max_iters"_a, "remove_thin"_a,
             "The public delete_spurs: picks the mask or the label rule. Returns a\n"
             "bool array for a mask and (labels, n_removed) for a label image.")
        .def("expand_labels", [](ExpandEngine& e, const py::object& labels, int p, bool wrap, const std::string& mode,
                                 const py::object& axes, const py::object& exclude_axes) {
                 Input in(labels, "expand_labels");
                 const AxisChoice choice{axis_list(axes, "axes"), axis_list(exclude_axes, "exclude_axes")};
                 const bool clean = is_clean_mode(mode);
                 auto out = array_like<int32_t>(in.view.shape);
                 int32_t* dst = out.mutable_data();
                 { py::gil_scoped_release nogil; e.expand_labels(in.view, dst, p, wrap, clean, choice); }
                 return out;
             }, "labels"_a, "p"_a = 2, "wrap"_a = false, "mode"_a = "standard",
             "axes"_a = py::none(), "exclude_axes"_a = py::none(),
             "Voronoi label expansion under the L_p metric: p=1 (Manhattan,\n"
             "Saito-Toriwaki sweep) or p=2 (Euclidean, Felzenszwalb envelope).\n"
             "wrap=True makes the expansion toroidal. mode='clean' adds sticky\n"
             "bridge and stub barriers. axes or exclude_axes limits growth to\n"
             "some axes: each slice along the others is expanded on its own.")
        .def("expand_labels_with_dist", [](ExpandEngine& e, const py::object& labels, int p, bool wrap,
                                           const py::object& axes, const py::object& exclude_axes) {
                 Input in(labels, "expand_labels_with_dist");
                 const AxisChoice choice{axis_list(axes, "axes"), axis_list(exclude_axes, "exclude_axes")};
                 auto out = array_like<int32_t>(in.view.shape);
                 auto dist = array_like<double>(in.view.shape);
                 int32_t* out_ptr = out.mutable_data();
                 double* dist_ptr = dist.mutable_data();
                 { py::gil_scoped_release nogil; e.expand_labels_with_dist(in.view, out_ptr, dist_ptr, p, wrap, choice); }
                 return py::make_tuple(out, dist);
             }, "labels"_a, "p"_a = 2, "wrap"_a = false, "axes"_a = py::none(), "exclude_axes"_a = py::none(),
             "As expand_labels, and the distance to the nearest label pixel:\n"
             "Euclidean for p=2, L1 for p=1. Returns (int32, float64) arrays.")
        .def("per_class_min_edt", [](ExpandEngine& e, const py::object& labels, const py::object& class_of, int n_classes,
                                     int p, bool wrap) {
                 Input in(labels, "per_class_min_edt"), classes(class_of, "class_of");
                 if (classes.view.ndim() != 1) throw std::invalid_argument("class_of must be one-dimensional");
                 std::vector<int32_t> table(static_cast<size_t>(classes.view.size()));
                 copy_to_int32(classes.view, table.data(), "class_of", /*integer_only=*/true);
                 if (n_classes < 1) throw std::invalid_argument("per_class_min_edt: n_classes must be >= 1");
                 std::vector<int64_t> shape = in.view.shape;
                 shape.insert(shape.begin(), n_classes);
                 auto out = array_like<double>(shape);
                 double* dst = out.mutable_data();
                 {
                     py::gil_scoped_release nogil;
                     e.per_class_min_edt(in.view, table.data(), static_cast<int64_t>(table.size()), n_classes, dst, p, wrap);
                 }
                 return out;
             }, "labels"_a, "class_of"_a, "n_classes"_a, "p"_a = 2, "wrap"_a = false,
             "Per-class minimum distance fields. class_of[u] in 1..K is the class of\n"
             "label u, or 0 to exclude it. Returns (K, *labels.shape) float64 with\n"
             "out[c-1] = distance from each pixel to the nearest pixel of any label\n"
             "in class c, or +inf when there is none. Cost: K expand passes.")
        .def("pairwise_nearest_distance", [](ExpandEngine& e, const py::object& labels, int n_labels, int p, bool wrap) {
                 Input in(labels, "pairwise_nearest_distance");
                 if (n_labels < 1) throw std::invalid_argument("pairwise_nearest_distance: n_labels must be >= 1");
                 auto out = array_like<double>({n_labels, n_labels});
                 double* dst = out.mutable_data();
                 { py::gil_scoped_release nogil; e.pairwise_nearest_distance(in.view, n_labels, dst, p, wrap); }
                 return out;
             }, "labels"_a, "n_labels"_a, "p"_a = 2, "wrap"_a = false,
             "Matrix D[a, b] = smallest distance from any pixel of label a+1 to any\n"
             "pixel of label b+1. The diagonal is 0; missing labels give +inf.\n"
             "Cost: N expand passes.")
        .def("format_labels", [](ExpandEngine& e, const py::object& labels, bool first_seen, bool clean, int64_t min_area,
                                 bool despur, const py::object& background, bool ignore, bool report) -> py::tuple {
                 Input in(labels, "format_labels");
                 FormatOptions opt;
                 opt.first_seen = first_seen;
                 opt.clean = clean;
                 opt.min_area = min_area;
                 opt.despur = despur;
                 opt.ignore = ignore;
                 opt.background = marker(background);
                 auto out = array_like<int32_t>(in.view.shape);
                 int32_t* dst = out.mutable_data();
                 FormatResult r;
                 { py::gil_scoped_release nogil; r = e.format_labels(in.view, dst, opt); }
                 if (report) return py::make_tuple(out, r.n_labels, r.n_removed, r.had_disjoint);
                 return py::tuple(py::make_tuple(out, r.n_labels));
             }, "labels"_a, "first_seen"_a = false, "clean"_a = false, "min_area"_a = FormatOptions{}.min_area,
             "despur"_a = false, "background"_a = py::none(), "ignore"_a = false, "report"_a = false,
             "Compact labels to background 0 and cells 1..N; see\n"
             "ncolor.format_labels for the options. Returns (labels, n_labels),\n"
             "plus (n_removed, had_disjoint) with report=True.")
        .def("release", &ExpandEngine::release,
             "Free the persistent scratch buffers; the next call reallocates.");

    py::class_<PreparedRaster>(m, "PreparedRaster")
        .def(py::init<>())
        .def_property_readonly("shape", [](const PreparedRaster& p) { return p.shape; })
        .def_property_readonly("n_labels", [](const PreparedRaster& p) { return p.n_vertices; })
        .def_property_readonly("nbytes", &PreparedRaster::nbytes);

    const LabelOptions d;
    py::class_<Solver>(m, "Solver",
        "Labels in, colors out: compact, expand, find neighbors, color, and\n"
        "render, on one persistent thread pool with reused buffers.\n"
        "\n"
        "Supports any ndim >= 2. conn in [1, ndim] follows\n"
        "scipy.ndimage.generate_binary_structure (2D conn=2 is\n"
        "8-connectivity; 3D conn=3 is 26-connectivity).\n"
        "\n"
        "n_threads: -1 (default), 0, or negative uses the cached\n"
        "calibration; 0 < x < 1 is a fraction of os.cpu_count(); N >= 1 is\n"
        "an exact thread count.")
        .def(py::init([](double n_threads, int group) {
                 return std::make_unique<Solver>(resolve_threads(n_threads), group);
             }), "n_threads"_a = -1.0, "pool_group"_a = 0)
        .def_property_readonly("n_threads", &Solver::n_threads)
        .def("label", [](Solver& s, const py::object& mask, int n_colors, int max_depth, int rand_period, int conn, int p,
                         bool capture_stages, bool format_input, bool expand, const py::object& out_arg,
                         int color_mode, bool wrap, bool first_seen, const py::object& weight_objective,
                         const py::object& de_table, const py::object& weight_mode, const py::object& extra_edges,
                         int connect_radius, int despur_iters, bool despur_remove_thin, int min_contact,
                         const std::string& expand_mode, const py::object& soft_extra_edges, int soft_conn,
                         int soft_radius, bool clean_mask, const py::object& expand_axes,
                         const py::object& expand_exclude_axes, PreparedRaster* prepared, bool retain_layout, bool split) {
                 validate_coloring_budget(n_colors, max_depth);
                 Input in(mask, "label");
                 const Edges extra(extra_edges, "extra_edges", "(E, 2) int array of 1-indexed cell-pair constraints");
                 const Edges soft(soft_extra_edges, "soft_extra_edges", "(E, 2) int array of 1-indexed cell-pair preferences");
                 const Doubles palette = palette_array(de_table, n_colors);
                 LabelOptions o;
                 o.n_colors = n_colors; o.max_depth = max_depth; o.rand_period = rand_period;
                 o.conn = conn; o.p = p; o.capture_stages = capture_stages;
                 o.format_input = format_input; o.expand = expand; o.expand_mode = expand_mode;
                 o.expand_axes = {axis_list(expand_axes, "expand_axes"), axis_list(expand_exclude_axes, "expand_exclude_axes")};
                 o.color_mode = color_mode; o.wrap = wrap; o.first_seen = first_seen;
                 o.weight_objective = objective(weight_objective); o.weight_mode = reducer(weight_mode);
                 o.de_table = de_table.is_none() ? nullptr : palette.data();
                 o.extra_edges = extra.list; o.soft_extra_edges = soft.list;
                 o.connect_radius = connect_radius; o.min_contact = min_contact;
                 o.despur_iters = despur_iters; o.despur_remove_thin = despur_remove_thin;
                 o.soft_conn = soft_conn; o.soft_radius = soft_radius;
                 o.clean_mask = clean_mask; o.retain_layout = retain_layout; o.split = split;
                 auto out = prepared ? py::array_t<uint8_t>(0) : output_image(out_arg, in.view.shape);
                 uint8_t* dst = prepared ? nullptr : out.mutable_data();
                 int used;
                 { py::gil_scoped_release nogil; used = s.label(in.view, o, dst, prepared); }
                 return py::make_tuple(out, used);
             },
             "mask"_a, "n_colors"_a = d.n_colors, "max_depth"_a = d.max_depth, "rand_period"_a = d.rand_period,
             "conn"_a = d.conn, "p"_a = d.p, "capture_stages"_a = d.capture_stages,
             "format_input"_a = d.format_input, "expand"_a = d.expand, "out"_a = py::none(),
             "color_mode"_a = d.color_mode, "wrap"_a = d.wrap, "first_seen"_a = d.first_seen,
             "weight_objective"_a = d.weight_objective, "de_table"_a = py::none(), "weight_mode"_a = d.weight_mode,
             "extra_edges"_a = py::none(), "connect_radius"_a = d.connect_radius,
             "despur_iters"_a = d.despur_iters, "despur_remove_thin"_a = d.despur_remove_thin,
             "min_contact"_a = d.min_contact, "expand_mode"_a = d.expand_mode, "soft_extra_edges"_a = py::none(),
             "soft_conn"_a = d.soft_conn, "soft_radius"_a = d.soft_radius, "clean_mask"_a = d.clean_mask,
             "expand_axes"_a = py::none(), "expand_exclude_axes"_a = py::none(),
             "_prepared"_a = nullptr, "_retain_layout"_a = d.retain_layout, "split"_a = d.split,
             "Color a label image. See ncolor.label for the options and\n"
             "LabelOptions in engine.hpp for the ones only used here. ``out`` is\n"
             "an optional uint8 array of the input's shape to write into.\n"
             "Returns (colors, n_colors_used).")
        .def("color_prepared", [](Solver& s, const PreparedRaster& prepared, int n_colors, int max_depth,
                                  const py::object& de_table, const py::object& out_arg, bool render) {
                 validate_coloring_budget(n_colors, max_depth);
                 const Doubles palette = palette_array(de_table, n_colors);
                 // An explicit output buffer is filled even for lookup-table callers.
                 render = render || !out_arg.is_none();
                 auto out = render ? output_image(out_arg, prepared.shape) : py::array_t<uint8_t>(0);
                 uint8_t* dst = render ? out.mutable_data() : nullptr;
                 const double* colors = de_table.is_none() ? nullptr : palette.data();
                 int used;
                 { py::gil_scoped_release nogil; used = s.color_prepared(prepared, dst, n_colors, max_depth, colors); }
                 return py::make_tuple(out, used);
             }, "prepared"_a, "n_colors"_a = d.n_colors, "max_depth"_a = d.max_depth,
             "de_table"_a = py::none(), "out"_a = py::none(), "render"_a = true)
        .def("connect", [](Solver& s, const py::object& mask, int conn, bool wrap) {
                 Input in(mask, "connect");
                 std::vector<std::pair<int32_t, int32_t>> pairs;
                 { py::gil_scoped_release nogil; pairs = s.connect(in.view, conn, wrap); }
                 return to_array(pairs);
             }, "mask"_a, "conn"_a = d.conn, "wrap"_a = d.wrap,
             "Unique (lo, hi) pairs of labels that share a boundary under\n"
             "connectivity conn, as an (M, 2) int32 array. wrap=True also joins\n"
             "opposite image edges.")
        .def("color_graph", [](Solver& s, const py::object& edges, const std::optional<int>& n_vertices, int n_colors,
                               int max_depth, int rand_period, const py::object& soft_edges, int color_mode,
                               bool capture_stages) {
                 const Edges hard(edges, "edges", "(M, 2) int array of 0-indexed vertex pairs");
                 const Edges soft(soft_edges, "soft_edges", "(E, 2) int array of 0-indexed vertex pairs");
                 const int32_t n = n_vertices ? *n_vertices : infer_vertex_count(hard.list);
                 if (n < 0) throw std::invalid_argument("n_vertices must be >= 0; got " + std::to_string(n));
                 py::array_t<uint8_t> out(static_cast<py::ssize_t>(n));
                 uint8_t* dst = out.mutable_data();
                 int used;
                 {
                     py::gil_scoped_release nogil;
                     used = s.color_graph(hard.list, n, dst, n_colors, max_depth, soft.list, rand_period,
                                          color_mode, capture_stages);
                 }
                 return py::make_tuple(out, used);
             }, "edges"_a, "n_vertices"_a = py::none(), "n_colors"_a = d.n_colors, "max_depth"_a = d.max_depth,
             "rand_period"_a = d.rand_period, "soft_edges"_a = py::none(), "color_mode"_a = d.color_mode,
             "capture_stages"_a = false,
             "Color an abstract graph with the picker label() uses. ``edges`` is an\n"
             "(M, 2) integer array of 0-indexed vertex pairs; duplicate, reversed,\n"
             "self, and out-of-range entries are dropped. ``soft_edges`` should\n"
             "differ when possible. Returns (colors uint8[n_vertices], n_used).")
        .def("get_last_stages", &Solver::last_stages,
             "Per-stage milliseconds of the latest call made with capture_stages=True.")
        .def("get_last_lut", [](const Solver& s) { return to_array(s.last_lut()); },
             "Color of each compacted label from the latest call: lut[0] = 0 for\n"
             "background and lut[k] for label k in 1..N.")
        .def("get_last_n_conflicts", &Solver::last_n_conflicts,
             "Adjacent pairs sharing a color after the latest call. 0 means the\n"
             "coloring is valid; nonzero means the search ran out of budget.")
        .def("get_last_n_soft_violations", &Solver::last_n_soft_violations,
             "Soft edges whose endpoints share a color after the latest call.")
        .def("get_last_soft_pairs", [](const Solver& s) { return to_array(s.last_soft_pairs()); },
             "Soft pairs the latest label() call found, as an (M, 2) int32 array of\n"
             "compacted labels with hard pairs excluded. Empty without a soft kernel.")
        .def("release", &Solver::release,
             "Free every persistent scratch buffer; the next call reallocates.");

    // Serial counterparts of the engine methods, plus graph utilities.

    m.def("cc_label", [](const py::object& mask, std::optional<int> conn) {
              return components(mask, [&](const ArrayView& in, int32_t* out) {
                  return component_labels<false>(in, out, conn.value_or(DEFAULT_CONN), nullptr, 1); });
          }, "mask"_a, "conn"_a = py::none(),
          "N-D connected components. Returns (labels, n_components), with int32\n"
          "labels 1..N in raster order and 0 for background.");
    m.def("cc_label_per_label", [](const py::object& input, std::optional<int> conn) {
              return components_by_label(input, [&](const ArrayView& in, int32_t* out, std::vector<int32_t>& sources) {
                  return component_labels<true>(in, out, conn.value_or(DEFAULT_CONN), nullptr, 1, &sources); });
          }, "input"_a, "conn"_a = py::none(),
          "Components in which pixels merge only when they share a nonzero value.\n"
          "Returns (labels, n_components, source_labels).");
    m.def("regionprops", [](const py::object& labels, int n_labels) {
              return properties(labels, [&](const ArrayView& in) { return region_properties(in, n_labels, nullptr, 1); });
          }, "labels"_a, "n_labels"_a = 0,
          "Area, bounding box, and centroid of each label in a 1..N image, as a\n"
          "dict of arrays. n_labels=0 uses the largest label present.");
    m.def("delete_spurs", [](const py::object& mask, int hole_threshold, int conn_kind, int threshold, int max_iter) {
              return cleaned_mask(mask, [&](const ArrayView& in, bool* out) {
                  binary_spurs(in, out, hole_threshold, conn_kind, threshold, max_iter, nullptr, 1); });
          }, "mask"_a, "hole_threshold"_a = 5, "conn_kind"_a = 1, "threshold"_a = -1, "max_iter"_a = -1,
          "Mask cleanup: fill holes of up to hole_threshold pixels, then strip\n"
          "pixels with fewer than threshold (default ndim) foreground neighbors.\n"
          "conn_kind counts face neighbors (1) or all of them (ndim). Isolated\n"
          "pixels stay. max_iter < 0 runs to convergence.");
    m.def("delete_spurs_labels", [](const py::object& labels, int threshold, int max_iters, int n_threads, bool remove_thin) {
              return cleaned_labels(labels, [&](void* data, const ArrayView& in) {
                  return label_spurs(data, in.dtype, in.shape, threshold, max_iters,
                                     n_threads > 0 ? n_threads : default_threads(), remove_thin); });
          }, "labels"_a, "threshold"_a = 1, "max_iters"_a = 20, "n_threads"_a = 0, "remove_thin"_a = false,
          "Zero pixels with at most threshold face neighbors of the same label, for\n"
          "up to max_iters rounds. remove_thin=True also zeros pixels whose only two\n"
          "same-label neighbors are opposite each other. Returns (labels, n_removed).");

    m.def("two_hop_csr", [](const py::object& adj_indptr, const py::object& adj_indices) {
              const Ints ip(adj_indptr, "adj_indptr"), ix(adj_indices, "adj_indices");
              std::vector<int32_t> indptr, indices;
              { py::gil_scoped_release nogil; two_hop_csr(csr(ip, ix), indptr, indices); }
              return py::make_tuple(to_array(indptr), to_array(indices));
          }, "adj_indptr"_a, "adj_indices"_a,
          "Two-hop neighbors of a symmetric CSR graph, in both directions.");
    m.def("symmetric_pair_csr", [](const py::object& pair_u, const py::object& pair_v, const Doubles& pair_w, int32_t n) {
              const Ints u(pair_u, "pair_u"), v(pair_v, "pair_v");
              if (pair_w.ndim() != 1 || u.size != v.size || u.size != pair_w.size())
                  throw std::invalid_argument("symmetric_pair_csr: u/v/w size mismatch");
              std::vector<int32_t> indptr, indices;
              std::vector<double> weights;
              { py::gil_scoped_release nogil; symmetric_pair_csr(u.data, v.data, pair_w.data(), u.size, n, indptr, indices, weights); }
              return py::make_tuple(to_array(indptr), to_array(indices), to_array(weights));
          }, "pair_u"_a, "pair_v"_a, "pair_w"_a, "N"_a,
          "Symmetric weighted CSR from (u, v, w) triples. Returns\n"
          "(indptr, indices, weights).");

    const KempeSAParams k;
    m.def("kempe_sa", [](const py::object& initial_colors, const py::object& adj_indptr, const py::object& adj_indices,
                         const py::object& twohop_indptr, const py::object& twohop_indices,
                         const py::object& iou_indptr, const py::object& iou_indices, const Doubles& iou_weights,
                         int n_colors, double alpha_2hop, double gamma_iou, int n_iters, int patience,
                         double T0, double T_min, double alpha_cool, uint64_t rng_seed) {
              const Ints ap(adj_indptr, "adj_indptr"), ax(adj_indices, "adj_indices"),
                  tp(twohop_indptr, "twohop_indptr"), tx(twohop_indices, "twohop_indices"),
                  wp(iou_indptr, "iou_indptr"), wx(iou_indices, "iou_indices"),
                  initial(initial_colors, "initial_colors");
              if (iou_weights.ndim() != 1) throw std::invalid_argument("iou_weights must be one-dimensional");
              KempeSAParams params;
              params.n_colors = n_colors; params.alpha_2hop = alpha_2hop; params.gamma_iou = gamma_iou;
              params.n_iters = n_iters; params.patience = patience; params.T0 = T0; params.T_min = T_min;
              params.alpha_cool = alpha_cool; params.rng_seed = rng_seed;
              std::vector<uint8_t> colors;
              double loss;
              {
                  py::gil_scoped_release nogil;
                  loss = anneal_colors(initial.data, initial.size, csr(ap, ax), csr(tp, tx), csr(wp, wx),
                                       iou_weights.data(), iou_weights.size(), params, colors);
              }
              return py::make_tuple(to_array(colors), loss);
          },
          "initial_colors"_a, "adj_indptr"_a, "adj_indices"_a, "twohop_indptr"_a, "twohop_indices"_a,
          "iou_indptr"_a, "iou_indices"_a, "iou_weights"_a, "n_colors"_a = k.n_colors,
          "alpha_2hop"_a = k.alpha_2hop, "gamma_iou"_a = k.gamma_iou, "n_iters"_a = k.n_iters,
          "patience"_a = k.patience, "T0"_a = k.T0, "T_min"_a = k.T_min, "alpha_cool"_a = k.alpha_cool,
          "rng_seed"_a = k.rng_seed,
          "Kempe-component simulated annealing for 4-coloring.\n"
          "Loss = alpha_2hop * #2-hop_same + gamma_iou * sum(w * 1[same]).\n"
          "All CSR arrays must store both directions. Returns\n"
          "(final_colors, best_loss).");
}
