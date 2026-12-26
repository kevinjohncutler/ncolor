/*
 * ncolor_c.cpp: implements ncolor_c.h on top of engine.hpp.
 *
 * Only conversions live here: option names to the engine's option structs,
 * exceptions to status codes, and vectors to arrays the caller can read.
 */

#ifndef NCOLOR_BUILD
#define NCOLOR_BUILD
#endif
#include "ncolor_c.h"

#include <set>

#include "engine.hpp"

using namespace ncolor_cpp;

static_assert(static_cast<int>(DType::U8) == NCOLOR_U8 && static_cast<int>(DType::I8) == NCOLOR_I8 &&
              static_cast<int>(DType::F32) == NCOLOR_F32 && static_cast<int>(DType::F64) == NCOLOR_F64,
              "ncolor_dtype must match DType");

namespace {

thread_local std::string last_error;

template <typename Body>
int guarded(Body&& body) {
    try {
        last_error.clear();
        return static_cast<int>(body());
    } catch (const std::invalid_argument& e) { last_error = e.what(); return NCOLOR_INVALID; }
    catch (const std::overflow_error& e) { last_error = e.what(); return NCOLOR_OVERFLOW; }
    catch (const std::bad_alloc&) { last_error = "out of memory"; return NCOLOR_NO_MEMORY; }
    catch (const std::exception& e) { last_error = e.what(); return NCOLOR_FAILED; }
}

struct Array {
    std::vector<char> bytes;
    DType dtype = DType::I32;
    int64_t count = 0;
};

size_t element_size(DType t) {
    size_t size = 0;
    dispatch_dtype("array", t, [&](auto* tag) { size = sizeof(*tag); });
    return size;
}

Array copy_array(const void* data, DType dtype, int64_t count) {
    Array a;
    a.dtype = dtype;
    a.count = count;
    a.bytes.resize(static_cast<size_t>(count) * element_size(dtype));
    if (!a.bytes.empty()) std::memcpy(a.bytes.data(), data, a.bytes.size());
    return a;
}
Array to_array(const std::vector<uint8_t>& v) { return copy_array(v.data(), DType::U8, static_cast<int64_t>(v.size())); }
Array to_array(const std::vector<int32_t>& v) { return copy_array(v.data(), DType::I32, static_cast<int64_t>(v.size())); }
Array to_array(const std::vector<int64_t>& v) { return copy_array(v.data(), DType::I64, static_cast<int64_t>(v.size())); }
Array to_array(const std::vector<double>& v) { return copy_array(v.data(), DType::F64, static_cast<int64_t>(v.size())); }
Array to_array(const std::vector<std::pair<int32_t, int32_t>>& pairs) {
    std::vector<int32_t> flat;
    flat.reserve(2 * pairs.size());
    for (const auto& p : pairs) { flat.push_back(p.first); flat.push_back(p.second); }
    return to_array(flat);
}

DType checked_dtype(int dtype) {
    if (dtype < NCOLOR_U8 || dtype > NCOLOR_F64) throw std::invalid_argument("unknown dtype code");
    return static_cast<DType>(dtype);
}

ArrayView image(const void* data, int dtype, int ndim, const int64_t* shape) {
    if (ndim < 1 || ndim > FIND_PAIRS_MAX_NDIM) throw std::invalid_argument("images need 1 to 64 dimensions");
    ArrayView view{data, checked_dtype(dtype), std::vector<int64_t>(shape, shape + ndim)};
    for (int64_t extent : view.shape) if (extent < 0) throw std::invalid_argument("negative image extent");
    return view;
}

// Each engine gets a pool of its own.
int next_pool_group() {
    static std::atomic<int> next{1 << 30};
    return next.fetch_add(1);
}

}  // namespace

struct ncolor_options {
    std::map<std::string, std::variant<double, std::string, Array>> values;
};

struct ncolor_prepared { PreparedRaster data; };

struct ncolor_engine {
    int group;
    ExpandEngine tools;
    Solver solver;
    std::map<std::string, double> numbers;
    std::map<std::string, Array> results;

    ncolor_engine(int threads, int pool_group)
        : group(pool_group), tools(threads, pool_group), solver(threads, pool_group) {}
    void begin() { numbers.clear(); results.clear(); }
    // Publish the numbers every coloring leaves behind.
    int colored(int used) {
        numbers["n_conflicts"] = solver.last_n_conflicts();
        numbers["n_soft_violations"] = solver.last_n_soft_violations();
        return used;
    }
};

namespace {

// Hands named options to the fields that want them. finish() then rejects
// whatever no field asked for.
class Options {
public:
    Options(const ncolor_options* options, const char* function) : options_(options), function_(function) {}

    template <typename T>
    void read(const char* name, T& field) {
        const auto* value = find_(name);
        if (!value) return;
        if constexpr (std::is_same_v<T, std::string>) {
            const auto* text = std::get_if<std::string>(value);
            if (!text) fail_(name, "must be text");
            field = *text;
        } else {
            const double* number = std::get_if<double>(value);
            if (!number) fail_(name, "must be a number");
            if constexpr (std::is_same_v<T, bool>) field = *number != 0;
            else {
                if constexpr (std::is_integral_v<T>) {
                    if (std::trunc(*number) != *number || *number < static_cast<double>(std::numeric_limits<T>::min()) ||
                        *number >= std::ldexp(1.0, std::numeric_limits<T>::digits))
                        fail_(name, "must be a whole number in range");
                }
                field = static_cast<T>(*number);
            }
        }
    }

    // A named choice that may also be given as its number.
    void read(const char* name, int& field, int (*parse)(std::string)) {
        const auto* value = find_(name);
        const auto* text = value ? std::get_if<std::string>(value) : nullptr;
        if (text) field = parse(*text);
        else read(name, field);
    }

    void read(const char* name, EdgeList& field) {
        const Array* a = array_(name);
        if (!a) return;
        if (a->count % 2) fail_(name, "must hold pairs");
        if (a->count > INT32_MAX) throw std::overflow_error(std::string(name) + " exceeds int32 capacity");
        std::vector<int32_t>& copy = edges_.emplace_back(static_cast<size_t>(a->count));
        copy_to_int32({a->bytes.data(), a->dtype, {a->count}}, copy.data(), name, /*integer_only=*/true);
        field = {copy.data(), static_cast<int32_t>(a->count / 2), true};
    }

    void read(const char* name, PreviousColors& field) {
        if (!read_values_(name, colors_)) return;
        previous_.clear();
        for (double c : colors_) {
            if (!(c >= 0 && c <= 255)) fail_(name, "must hold colors from 0 to 255");
            previous_.push_back(static_cast<uint8_t>(c));
        }
        field = {previous_.data(), static_cast<int64_t>(previous_.size()), true};
    }

    // One axis number or an array of them.
    void read(const char* name, AxisChoice::List& field) {
        const auto* value = find_(name);
        if (!value) return;
        field.given = true;
        if (const auto* a = std::get_if<Array>(value)) {
            std::vector<int32_t> axes(static_cast<size_t>(a->count));
            copy_to_int32({a->bytes.data(), a->dtype, {a->count}}, axes.data(), name, /*integer_only=*/true);
            field.axes.assign(axes.begin(), axes.end());
        } else {
            int axis = 0;
            read(name, axis);
            field.axes = {axis};
        }
    }

    void read_palette(const char* name, const double*& field, int n_colors) {
        if (!read_values_(name, palette_)) return;
        const size_t side = static_cast<size_t>(n_colors) + 1;
        if (palette_.size() != side * side) fail_(name, "must have (n+1) * (n+1) values");
        field = palette_.data();
    }

    void read(const char* name, FormatOptions::Marker& field) {
        double value = 0;
        if (!find_(name)) return;
        read(name, value);
        field.given = true;
        field.exact = std::trunc(value) == value && std::fabs(value) < std::ldexp(1.0, 63);
        if (field.exact) field.value = static_cast<int64_t>(value);
    }

    void finish() const {
        if (!options_) return;
        for (const auto& entry : options_->values)
            if (!known_.count(entry.first))
                throw std::invalid_argument(std::string(function_) + ": unknown option '" + entry.first + "'");
    }

private:
    const std::variant<double, std::string, Array>* find_(const char* name) {
        known_.insert(name);
        if (!options_) return nullptr;
        const auto found = options_->values.find(name);
        return found == options_->values.end() ? nullptr : &found->second;
    }
    const Array* array_(const char* name) {
        const auto* value = find_(name);
        if (!value) return nullptr;
        const Array* a = std::get_if<Array>(value);
        if (!a) fail_(name, "must be an array");
        return a;
    }
    // An array of any type as doubles.
    bool read_values_(const char* name, std::vector<double>& values) {
        const Array* a = array_(name);
        if (!a) return false;
        dispatch_dtype(name, a->dtype, [&](auto* tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            const T* data = reinterpret_cast<const T*>(a->bytes.data());
            values.clear();
            for (int64_t i = 0; i < a->count; ++i) values.push_back(static_cast<double>(data[i]));
        });
        return true;
    }
    [[noreturn]] void fail_(const char* name, const char* problem) const {
        throw std::invalid_argument(std::string(function_) + ": option '" + name + "' " + problem);
    }

    const ncolor_options* options_;
    const char* function_;
    std::set<std::string> known_;
    std::vector<std::vector<int32_t>> edges_;
    std::vector<double> palette_, colors_;
    std::vector<uint8_t> previous_;
};

// Fills ``o`` with pointers into ``in``, which must outlive it.
void read_label_options(Options& in, LabelOptions& o) {
    in.read("n", o.n_colors);
    in.read("max_depth", o.max_depth);
    in.read("rand_period", o.rand_period);
    in.read("conn", o.conn);
    in.read("p", o.p);
    in.read("format_input", o.format_input);
    in.read("expand", o.expand);
    in.read("expand_mode", o.expand_mode);
    in.read("expand_axes", o.expand_axes.only);
    in.read("expand_exclude_axes", o.expand_axes.except);
    in.read("color_mode", o.color_mode);
    in.read("wrap", o.wrap);
    in.read("first_seen", o.first_seen);
    in.read("split", o.split);
    in.read("weight_objective", o.weight_objective, parse_weight_objective);
    in.read("weight_mode", o.weight_mode, parse_weight_mode);
    in.read_palette("de_table", o.de_table, o.n_colors);
    in.read("extra_edges", o.extra_edges);
    in.read("soft_extra_edges", o.soft_extra_edges);
    in.read("previous", o.previous);
    in.read("track_labels", o.track_labels);
    in.read("connect_radius", o.connect_radius);
    in.read("min_contact", o.min_contact);
    in.read("soft_conn", o.soft_conn);
    in.read("soft_radius", o.soft_radius);
    in.read("clean_mask", o.clean_mask);
    in.read("despur_iters", o.despur_iters);
    in.read("despur_remove_thin", o.despur_remove_thin);
    in.finish();
}

struct Metric { int p = 2; bool wrap = false; };

void read_growth(Options& in, Metric& m, AxisChoice& axes) {
    in.read("p", m.p);
    in.read("wrap", m.wrap);
    in.read("axes", axes.only);
    in.read("exclude_axes", axes.except);
}

Metric read_metric(const ncolor_options* options, const char* function) {
    Metric m;
    Options in(options, function);
    in.read("p", m.p);
    in.read("wrap", m.wrap);
    in.finish();
    return m;
}

int set(ncolor_options* o, const char* name, std::variant<double, std::string, Array> value) {
    o->values[name] = std::move(value);
    return 0;
}

}  // namespace

extern "C" {

const char* ncolor_last_error(void) { return last_error.c_str(); }

ncolor_engine* ncolor_engine_new(int n_threads) {
    ncolor_engine* e = nullptr;
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    n_threads = 0;
#endif
    guarded([&] {
        e = new ncolor_engine(n_threads > 0 ? n_threads : default_threads(), next_pool_group());
        return 0;
    });
    return e;
}
void ncolor_engine_free(ncolor_engine* e) { delete e; }
int ncolor_engine_threads(const ncolor_engine* e) { return e->solver.n_threads(); }
int ncolor_engine_release(ncolor_engine* e) {
    return guarded([&] { e->begin(); e->tools.release(); e->solver.release(); return 0; });
}

ncolor_options* ncolor_options_new(void) { return new (std::nothrow) ncolor_options; }
void ncolor_options_free(ncolor_options* o) { delete o; }
int ncolor_set_number(ncolor_options* o, const char* name, double value) {
    return guarded([&] { return set(o, name, value); });
}
int ncolor_set_text(ncolor_options* o, const char* name, const char* value) {
    return guarded([&] { return set(o, name, std::string(value)); });
}
int ncolor_set_array(ncolor_options* o, const char* name, const void* data, int dtype, int64_t count) {
    return guarded([&] {
        if (count < 0) throw std::invalid_argument("negative array length");
        return set(o, name, copy_array(data, checked_dtype(dtype), count));
    });
}

double ncolor_number(const ncolor_engine* e, const char* name) {
    const auto found = e->numbers.find(name);
    return found == e->numbers.end() ? std::numeric_limits<double>::quiet_NaN() : found->second;
}

const void* ncolor_result(ncolor_engine* e, const char* name, int* dtype, int64_t* count) {
    const void* data = nullptr;
    guarded([&] {
        const std::string wanted = name;
        auto found = e->results.find(wanted);
        if (found == e->results.end()) {
            // The solver's tables are only copied out when asked for.
            Array a;
            const bool colored = e->numbers.count("n_conflicts") != 0;
            if (colored && wanted == "lut") a = to_array(e->solver.last_lut());
            else if (colored && wanted == "labels") a = to_array(e->solver.last_sources());
            else if (colored && wanted == "colors_by_label") a = to_array(e->solver.last_colors_by_label());
            else if (colored && wanted == "soft_pairs") a = to_array(e->solver.last_soft_pairs());
            else throw std::invalid_argument("the latest call has no result '" + wanted + "'");
            found = e->results.emplace(wanted, std::move(a)).first;
        }
        const Array& a = found->second;
        if (dtype) *dtype = static_cast<int>(a.dtype);
        if (count) *count = a.count;
        static const char empty = 0;
        data = a.bytes.empty() ? &empty : a.bytes.data();
        return 0;
    });
    return data;
}

int ncolor_label(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                 const ncolor_options* options, uint8_t* out) {
    return guarded([&] {
        e->begin();
        LabelOptions o;
        Options in(options, "label");
        read_label_options(in, o);
        return e->colored(e->solver.label(image(labels, dtype, ndim, shape), o, out));
    });
}

ncolor_prepared* ncolor_prepare(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                const ncolor_options* options) {
    std::unique_ptr<ncolor_prepared> p;
    const int status = guarded([&] {
        e->begin();
        LabelOptions o;
        Options in(options, "prepare_labels");
        read_label_options(in, o);
        p = std::make_unique<ncolor_prepared>();
        e->solver.label(image(labels, dtype, ndim, shape), o, nullptr, &p->data);
        return 0;
    });
    return status < 0 ? nullptr : p.release();
}
void ncolor_prepared_free(ncolor_prepared* p) { delete p; }
int ncolor_prepared_labels(const ncolor_prepared* p) { return p->data.n_vertices; }

int ncolor_color_prepared(ncolor_engine* e, const ncolor_prepared* p, const ncolor_options* options, uint8_t* out) {
    return guarded([&] {
        e->begin();
        LabelOptions o;
        Options in(options, "color_prepared");
        in.read("n", o.n_colors);
        in.read("max_depth", o.max_depth);
        in.read_palette("de_table", o.de_table, o.n_colors);
        in.finish();
        return e->colored(e->solver.color_prepared(p->data, out, o.n_colors, o.max_depth, o.de_table));
    });
}

int ncolor_connect(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                   const ncolor_options* options) {
    return guarded([&] {
        e->begin();
        LabelOptions o;
        Options in(options, "connect");
        in.read("conn", o.conn);
        in.read("wrap", o.wrap);
        in.finish();
        const auto pairs = e->solver.connect(image(labels, dtype, ndim, shape), o.conn, o.wrap);
        e->results["pairs"] = to_array(pairs);
        return static_cast<int>(pairs.size());
    });
}

int ncolor_color_graph(ncolor_engine* e, const int32_t* edges, int n_edges, int n_vertices,
                       const ncolor_options* options, uint8_t* out) {
    return guarded([&] {
        e->begin();
        LabelOptions o;
        EdgeList soft;
        Options in(options, "color_graph");
        in.read("n", o.n_colors);
        in.read("max_depth", o.max_depth);
        in.read("rand_period", o.rand_period);
        in.read("color_mode", o.color_mode);
        in.read("soft_edges", soft);
        in.read("previous", o.previous);
        in.finish();
        return e->colored(e->solver.color_graph({edges, n_edges, true}, n_vertices, out, o.n_colors, o.max_depth,
                                                soft, o.rand_period, o.color_mode, false, o.previous));
    });
}
int ncolor_vertex_count(const int32_t* edges, int n_edges) {
    return guarded([&] { return infer_vertex_count({edges, n_edges, true}); });
}

int ncolor_color_contacts(ncolor_engine* e, const int32_t* labels, int n_labels, const int32_t* hard, int n_hard,
                          const int32_t* soft, int n_soft, const ncolor_options* options) {
    return guarded([&] {
        e->begin();
        LabelOptions o;
        Options in(options, "color_contacts");
        in.read("n", o.n_colors);
        in.read("max_depth", o.max_depth);
        in.read("rand_period", o.rand_period);
        in.read("color_mode", o.color_mode);
        in.read("previous", o.previous);
        in.finish();
        return e->colored(e->solver.color_contacts(labels, n_labels, {hard, n_hard, true}, {soft, n_soft, true}, o));
    });
}

int ncolor_format_labels(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                         const ncolor_options* options, int32_t* out) {
    return guarded([&] {
        e->begin();
        FormatOptions o;
        Options in(options, "format_labels");
        in.read("clean", o.clean);
        in.read("min_area", o.min_area);
        in.read("despur", o.despur);
        in.read("ignore", o.ignore);
        in.read("first_seen", o.first_seen);
        in.read("background", o.background);
        in.finish();
        const FormatResult r = e->tools.format_labels(image(labels, dtype, ndim, shape), out, o);
        e->numbers = {{"n_labels", r.n_labels}, {"n_removed", r.n_removed}, {"had_disjoint", r.had_disjoint}};
        return r.n_labels;
    });
}

int ncolor_expand_labels(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                         const ncolor_options* options, int32_t* out) {
    return guarded([&] {
        e->begin();
        Metric m;
        AxisChoice axes;
        std::string mode = "standard";
        Options in(options, "expand_labels");
        read_growth(in, m, axes);
        in.read("mode", mode);
        in.finish();
        e->tools.expand_labels(image(labels, dtype, ndim, shape), out, m.p, m.wrap, is_clean_mode(mode), axes);
        return 0;
    });
}

int ncolor_expand_with_distance(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                const ncolor_options* options, int32_t* out, double* distance) {
    return guarded([&] {
        e->begin();
        Metric m;
        AxisChoice axes;
        Options in(options, "expand_with_distance");
        read_growth(in, m, axes);
        in.finish();
        e->tools.expand_labels_with_dist(image(labels, dtype, ndim, shape), out, distance, m.p, m.wrap, axes);
        return 0;
    });
}

int ncolor_connected_components(ncolor_engine* e, const void* pixels, int dtype, int ndim, const int64_t* shape,
                                const ncolor_options* options, int32_t* out) {
    return guarded([&] {
        e->begin();
        int conn = DEFAULT_CONN;
        bool per_label = false;
        Options in(options, "connected_components");
        in.read("conn", conn);
        in.read("per_label", per_label);
        in.finish();
        const ArrayView view = image(pixels, dtype, ndim, shape);
        if (!per_label) return e->tools.connected_components(view, out, conn);
        std::vector<int32_t> sources;
        const int32_t n = e->tools.components_per_label(view, out, conn, sources);
        e->results["source_labels"] = to_array(sources);
        return n;
    });
}

int ncolor_split_labels(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                        const ncolor_options* options, int32_t* out) {
    return guarded([&] {
        e->begin();
        bool wrap = false;
        Options in(options, "split_labels");
        in.read("wrap", wrap);
        in.finish();
        std::vector<int64_t> sources;
        const int32_t n = e->tools.split_labels(image(labels, dtype, ndim, shape), out, wrap, sources);
        e->results["source_labels"] = to_array(sources);
        return n;
    });
}

int ncolor_regionprops(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                       const ncolor_options* options) {
    return guarded([&] {
        e->begin();
        int n_labels = 0;
        Options in(options, "regionprops");
        in.read("n_labels", n_labels);
        in.finish();
        const RegionProps r = e->tools.regionprops(image(labels, dtype, ndim, shape), n_labels);
        e->results["area"] = to_array(r.area);
        e->results["bbox_min"] = to_array(r.bbox_min);
        e->results["bbox_max"] = to_array(r.bbox_max);
        e->results["centroid"] = to_array(r.centroid);
        return r.n_labels;
    });
}

int ncolor_delete_spurs(ncolor_engine* e, const void* pixels, int dtype, int ndim, const int64_t* shape,
                        const ncolor_options* options, int32_t* out) {
    return guarded([&] {
        e->begin();
        SpurOptions o;
        Options in(options, "delete_spurs");
        in.read("kind", o.kind);
        in.read("mode", o.mode);
        in.read("hole_threshold", o.hole_threshold);
        in.read("threshold", o.threshold);
        in.read("max_iter", o.max_iter);
        in.read("max_iters", o.max_iters);
        in.read("remove_thin", o.remove_thin);
        in.finish();
        const ArrayView view = image(pixels, dtype, ndim, shape);
        const SpurPlan plan = plan_spurs(view, o);
        e->numbers["is_mask"] = plan.binary;
        if (plan.binary) {
            const std::unique_ptr<bool[]> mask(new bool[static_cast<size_t>(view.size())]);
            e->tools.delete_spurs(view, mask.get(), plan);
            std::copy(mask.get(), mask.get() + view.size(), out);
        } else {
            e->numbers["n_removed"] = static_cast<double>(e->tools.delete_spurs(view, out, plan));
        }
        return 0;
    });
}

int ncolor_class_distance(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                          const int32_t* class_of, int n_class_of, int n_classes,
                          const ncolor_options* options, double* out) {
    return guarded([&] {
        e->begin();
        const Metric m = read_metric(options, "class_distance");
        e->tools.per_class_min_edt(image(labels, dtype, ndim, shape), class_of, n_class_of, n_classes, out, m.p, m.wrap);
        return 0;
    });
}

int ncolor_label_distances(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                           int n_labels, const ncolor_options* options, double* out) {
    return guarded([&] {
        e->begin();
        const Metric m = read_metric(options, "label_distances");
        e->tools.pairwise_nearest_distance(image(labels, dtype, ndim, shape), n_labels, out, m.p, m.wrap);
        return 0;
    });
}

int ncolor_two_hop(ncolor_engine* e, const int32_t* indptr, int n_indptr, const int32_t* indices, int n_indices) {
    return guarded([&] {
        e->begin();
        std::vector<int32_t> ip, ix;
        const int32_t n = two_hop_csr({indptr, n_indptr, indices, n_indices}, ip, ix);
        e->results["indptr"] = to_array(ip);
        e->results["indices"] = to_array(ix);
        return n;
    });
}

int ncolor_symmetric_graph(ncolor_engine* e, const int32_t* u, const int32_t* v, const double* w, int n_pairs,
                           int n_vertices) {
    return guarded([&] {
        e->begin();
        std::vector<int32_t> ip, ix;
        std::vector<double> weights;
        symmetric_pair_csr(u, v, w, n_pairs, n_vertices, ip, ix, weights);
        e->results["indptr"] = to_array(ip);
        e->results["indices"] = to_array(ix);
        e->results["weights"] = to_array(weights);
        return n_vertices;
    });
}

int ncolor_anneal(ncolor_engine* e, int n_vertices, const int32_t* indptr, const int32_t* indices,
                  const int32_t* two_hop_indptr, const int32_t* two_hop_indices, const int32_t* weighted_indptr,
                  const int32_t* weighted_indices, const double* weights, const ncolor_options* options,
                  uint8_t* colors) {
    return guarded([&] {
        e->begin();
        KempeSAParams k;
        Options in(options, "anneal");
        in.read("n_colors", k.n_colors);
        in.read("alpha_2hop", k.alpha_2hop);
        in.read("gamma_iou", k.gamma_iou);
        in.read("n_iters", k.n_iters);
        in.read("patience", k.patience);
        in.read("T0", k.T0);
        in.read("T_min", k.T_min);
        in.read("alpha_cool", k.alpha_cool);
        in.read("rng_seed", k.rng_seed);
        in.finish();
        if (n_vertices < 0) throw std::invalid_argument("n_vertices must be >= 0");
        const int64_t rows = static_cast<int64_t>(n_vertices) + 1;
        const std::vector<int32_t> initial(colors, colors + n_vertices);
        std::vector<uint8_t> best;
        e->numbers["loss"] = anneal_colors(initial.data(), n_vertices, {indptr, rows, indices, indptr[n_vertices]},
            {two_hop_indptr, rows, two_hop_indices, two_hop_indptr[n_vertices]},
            {weighted_indptr, rows, weighted_indices, weighted_indptr[n_vertices]},
            weights, weighted_indptr[n_vertices], k, best);
        std::copy(best.begin(), best.end(), colors);
        return 0;
    });
}

}  // extern "C"
