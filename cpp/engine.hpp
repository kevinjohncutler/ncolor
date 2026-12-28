/*
 * engine.hpp: the whole of ncolor as plain C++, with no host language in it.
 *
 * Everything a binding needs is here: input dtypes, label compaction, option
 * defaults, validation, the pipeline, and the state kept between calls. The
 * bindings convert their host's arrays to ArrayView and call in:
 *
 *   binding.cpp    Python, through pybind11
 *   ncolor_c.cpp   C and anything with a C FFI, including the WebAssembly
 *                  build that js/ wraps
 *
 * A rule or default that two hosts would both need belongs in this file, not
 * in either of them. Errors are C++ exceptions: std::invalid_argument for bad
 * arguments and std::overflow_error for values that do not fit.
 */

#ifndef NCOLOR_ENGINE_HPP
#define NCOLOR_ENGINE_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "ncolor.hpp"
#include "label_runs.hpp"

namespace ncolor_cpp {

// ---- Input arrays --------------------------------------------------------

enum class DType { U8, U16, U32, U64, I8, I16, I32, I64, F32, F64 };

// A C-contiguous array owned by the caller. Boolean arrays are U8: the memory
// layout is identical and every kernel only asks whether a value is zero.
struct ArrayView {
    const void* data = nullptr;
    DType dtype = DType::I32;
    std::vector<int64_t> shape;

    int ndim() const { return static_cast<int>(shape.size()); }
    int64_t size() const {
        int64_t n = 1;
        for (int64_t extent : shape) n *= extent;
        return n;
    }
    template <typename T> const T* as() const { return static_cast<const T*>(data); }
};

// Call ``f`` with a null pointer of the matching element type:
//
//   dispatch_dtype("label", view.dtype, [&](auto* tag) {
//       using T = std::remove_pointer_t<decltype(tag)>;
//       ...view.as<T>()...
//   });
//
// Entry points that cast to int32 straight away take floats, because
// segmenters such as cellpose hand back label maps in float arrays; the
// range-checked cast truncates those toward zero. The rest pass
// ``allow_float = false``.
template <typename Func>
inline void dispatch_dtype(const char* api_name, DType dtype, Func&& f,
                           bool allow_float = true) {
    switch (dtype) {
        case DType::U8:  f(static_cast<uint8_t*>(nullptr));  return;
        case DType::U16: f(static_cast<uint16_t*>(nullptr)); return;
        case DType::U32: f(static_cast<uint32_t*>(nullptr)); return;
        case DType::U64: f(static_cast<uint64_t*>(nullptr)); return;
        case DType::I8:  f(static_cast<int8_t*>(nullptr));   return;
        case DType::I16: f(static_cast<int16_t*>(nullptr));  return;
        case DType::I32: f(static_cast<int32_t*>(nullptr));  return;
        case DType::I64: f(static_cast<int64_t*>(nullptr));  return;
        case DType::F32:
            if (allow_float) { f(static_cast<float*>(nullptr)); return; }
            break;
        case DType::F64:
            if (allow_float) { f(static_cast<double*>(nullptr)); return; }
            break;
    }
    throw std::invalid_argument(std::string(api_name) + ": unsupported dtype "
        "(need bool, uint8/16/32/64, int8/16/32/64" +
        (allow_float ? ", float32/64)" : ")"));
}

// Raised when a wide-dtype input holds a value the int32 engine cannot
// represent and the call must keep label identities. ``label`` and
// ``format_labels`` renumber anyway, so they compact such inputs instead.
[[noreturn]] inline void throw_label_overflow(const char* api_name) {
    throw std::overflow_error(std::string(api_name) +
        ": label values outside the int32 range (or NaN / inf). Compact the "
        "labels first, e.g. with ncolor.format_labels, which handles this "
        "automatically.");
}

// Copy any supported array to int32, refusing to wrap. With ``integer_only``
// a float that is not a finite whole number is an error instead of being
// truncated, which is the rule for edge lists.
inline void copy_to_int32(const ArrayView& in, int32_t* dst, const char* name,
                          bool integer_only = false, bool allow_float = true) {
    const int64_t n = in.size();
    dispatch_dtype(name, in.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* src = in.as<T>();
        bool ok = true;
        for (int64_t i = 0; i < n; ++i) {
            if constexpr (std::is_floating_point_v<T>) {
                if (integer_only && (!std::isfinite(src[i]) || std::trunc(src[i]) != src[i]))
                    throw std::invalid_argument(std::string(name) + " must contain finite integer values");
            }
            dst[i] = detail::checked_cast_int32<T>(src[i], ok);
        }
        if (!ok && integer_only)
            throw std::overflow_error(std::string(name) + " contains ids outside int32");
        if (!ok) throw_label_overflow(name);
    }, allow_float);
}

inline void require_finite(const ArrayView& in) {
    dispatch_dtype("labels", in.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if constexpr (std::is_floating_point_v<T>) {
            const T* src = in.as<T>();
            for (int64_t i = 0, n = in.size(); i < n; ++i)
                if (!std::isfinite(src[i])) throw std::invalid_argument("label array contains NaN or inf");
        }
    });
}

// A label as the engine reads it: fractions truncate toward zero.
template <typename T>
inline T whole_label(T v) {
    if constexpr (std::is_floating_point_v<T>) return std::trunc(v);
    else return v;
}

// Codes 1..K for the pixels ``keep`` accepts, in ascending order of their
// value; every other pixel gets 0. Returns K. Works on values of any width.
template <typename T, typename Keep>
inline int32_t rank_codes(const T* src, int64_t total, int32_t* dst, Keep keep) {
    std::vector<T> values;
    for (int64_t i = 0; i < total; ++i) {
        const T v = whole_label(src[i]);
        // Neighboring pixels usually repeat, so this keeps the sort short.
        if (keep(v) && (values.empty() || values.back() != v)) values.push_back(v);
    }
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    if (values.size() > static_cast<size_t>(INT32_MAX) - 1)
        throw std::overflow_error("label count exceeds int32 capacity");
    T last{};
    int32_t last_code = 0;
    for (int64_t i = 0; i < total; ++i) {
        const T v = whole_label(src[i]);
        if (!keep(v)) { dst[i] = 0; continue; }
        if (!last_code || v != last) {
            last = v;
            last_code = 1 + static_cast<int32_t>(
                std::lower_bound(values.begin(), values.end(), v) - values.begin());
        }
        dst[i] = last_code;
    }
    return static_cast<int32_t>(values.size());
}

// Dense int32 codes for labels that do not fit int32 themselves. The codes
// follow ascending order, which is what the engine's own compaction yields
// for an input that fits: 0 stays 0, a negative minimum becomes background
// the way the min-shift rule treats it, and an all-positive input keeps
// every value as a cell.
inline std::vector<int32_t> compact_wide_labels(const ArrayView& in) {
    const int64_t total = in.size();
    std::vector<int32_t> codes(static_cast<size_t>(total));
    require_finite(in);
    dispatch_dtype("compact_wide_labels", in.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* src = in.as<T>();
        rank_codes(src, total, codes.data(), [](T) { return true; });
        bool all_positive = true;
        for (int64_t i = 0; i < total && all_positive; ++i) all_positive = src[i] >= T{1};
        if (!all_positive) for (int32_t& c : codes) --c;
    });
    return codes;
}

// Tables indexed by label or vertex number are as large as the largest number,
// not as the data: one stray value of a billion would ask for hundreds of
// gigabytes and take the machine down with it. Numbers are plausible up to the
// count of ``entries`` that could hold them, or a million, which covers a
// small crop of a large image.
inline void check_table_size(int64_t largest, int64_t entries, const char* advice) {
    if (largest > std::max<int64_t>(entries, int64_t{1} << 20))
        throw std::invalid_argument("the largest number, " + std::to_string(largest) +
            ", is far beyond what the input can hold; " + advice);
}

// ---- Graph inputs --------------------------------------------------------

// (M, 2) vertex or label pairs. ``given`` tells an empty list from no list.
struct EdgeList {
    const int32_t* data = nullptr;
    int32_t count = 0;
    bool given = false;
};

// The smallest vertex count that covers every edge.
inline int32_t infer_vertex_count(const EdgeList& edges) {
    int32_t top = -1;
    for (int64_t i = 0; i < 2 * static_cast<int64_t>(edges.count); ++i)
        top = std::max(top, edges.data[i]);
    if (top == INT32_MAX) throw std::overflow_error("edges: vertex count exceeds int32 capacity");
    check_table_size(top, 2 * static_cast<int64_t>(edges.count), "renumber the vertices, or pass n_vertices");
    return top + 1;
}

// Colors to start from, indexed by label (or by vertex for a bare graph).
// 0, or an index past the end, means the cell has no earlier color.
struct PreviousColors {
    const uint8_t* data = nullptr;
    int64_t count = 0;
    bool given = false;

    uint8_t of(int64_t index) const { return index >= 0 && index < count ? data[index] : 0; }
};

struct CsrView {
    const int32_t* indptr = nullptr;
    int64_t n_indptr = 0;
    const int32_t* indices = nullptr;
    int64_t n_indices = 0;
};

// Returns the vertex count of a well-formed CSR graph.
inline int32_t validate_csr(const CsrView& g, const char* name, int32_t expected_n = -1) {
    auto fail = [&]() { throw std::invalid_argument(std::string(name) + " is not a valid CSR graph"); };
    if (g.n_indptr < 1) fail();
    if (g.n_indptr > INT32_MAX || g.n_indices > INT32_MAX)
        throw std::overflow_error(std::string(name) + " exceeds int32 capacity");
    const int32_t n = static_cast<int32_t>(g.n_indptr - 1);
    if (expected_n >= 0 && n != expected_n) fail();
    if (g.indptr[0] != 0 || g.indptr[n] != g.n_indices) fail();
    for (int32_t u = 0; u < n; ++u)
        if (g.indptr[u] < 0 || g.indptr[u] > g.indptr[u + 1] || g.indptr[u + 1] > g.n_indices) fail();
    for (int64_t j = 0; j < g.n_indices; ++j)
        if (g.indices[j] < 0 || g.indices[j] >= n) fail();
    return n;
}

inline int32_t two_hop_csr(const CsrView& adj, std::vector<int32_t>& indptr,
                           std::vector<int32_t>& indices) {
    const int32_t n = validate_csr(adj, "two_hop_csr");
    compute_two_hop_csr(adj.indptr, adj.indices, n, indptr, indices);
    return n;
}

inline void symmetric_pair_csr(const int32_t* u, const int32_t* v, const double* w,
                               int64_t n_pairs, int32_t n, std::vector<int32_t>& indptr,
                               std::vector<int32_t>& indices, std::vector<double>& weights) {
    if (n < 0 || n == INT32_MAX)
        throw std::invalid_argument("N must be nonnegative and below int32 capacity");
    if (n_pairs > INT32_MAX / 2)
        throw std::overflow_error("symmetric_pair_csr exceeds int32 edge capacity");
    for (int64_t i = 0; i < n_pairs; ++i) {
        if (u[i] < 0 || u[i] >= n || v[i] < 0 || v[i] >= n)
            throw std::invalid_argument("pair vertex outside [0, N)");
        if (!std::isfinite(w[i])) throw std::invalid_argument("pair weights must be finite");
    }
    build_symmetric_pair_csr(u, v, w, static_cast<int32_t>(n_pairs), n, indptr, indices, weights);
}

// Checked front end of kempe_sa(). Returns the best loss; ``colors`` receives
// the coloring that reached it.
inline double anneal_colors(const int32_t* initial, int64_t n_initial, const CsrView& adj,
                            const CsrView& two_hop, const CsrView& weighted,
                            const double* weights, int64_t n_weights,
                            const KempeSAParams& params, std::vector<uint8_t>& colors) {
    validate_color_count(params.n_colors);
    const int32_t n = validate_csr(adj, "kempe_sa adjacency");
    validate_csr(two_hop, "kempe_sa twohop", n);
    validate_csr(weighted, "kempe_sa weighted adjacency", n);
    if (n_initial != n || weighted.n_indices != n_weights)
        throw std::invalid_argument("kempe_sa: color or weight length mismatch");
    for (int64_t i = 0; i < n_weights; ++i)
        if (!std::isfinite(weights[i]))
            throw std::invalid_argument("kempe_sa weights must be finite");
    colors.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        if (initial[i] < 0 || initial[i] > params.n_colors)
            throw std::invalid_argument("initial_colors must be in [0, n_colors]");
        colors[i] = static_cast<uint8_t>(initial[i]);
    }
    return kempe_sa(n, adj.indptr, adj.indices, two_hop.indptr, two_hop.indices,
                    weighted.indptr, weighted.indices, weights, colors, params);
}

// ---- Thread pools -------------------------------------------------------
//
// A pool and the mutex that serializes calls on it are one object. Only
// one ``parallel()`` may be in flight per pool, so every engine method
// takes its pool's mutex for the duration of the call: engines that
// share a pool take turns, and engines holding private pools run at the
// same time. A binding whose host has a global lock (Python's GIL) must
// release it before calling in, so a thread waiting here can never block
// one that needs that lock to finish.
struct PoolSlot {
    explicit PoolSlot(int n) : pool(static_cast<size_t>(n <= 1 ? 1 : n)) {}
    ForkJoinPool pool;
    std::mutex mu;
};

// Pools are shared by (thread count, group). Group 0 is the process-wide
// default: the Solver and the ExpandEngine the module functions use both
// land on it, so the package holds one pool rather than one each. A
// caller wanting to work on several images at once takes a fresh group
// per worker (``ncolor.Engine`` in Python); the two engines within one group still
// share, since they are never in a call at the same time. The registry
// holds weak references, so a pool dies with the last engine using it
// (the SMT calibration builds and discards engines with two different
// counts back to back).
inline std::shared_ptr<PoolSlot> resolve_pool(int n_threads, int pool_group) {
    const int n = n_threads <= 1 ? 1 : n_threads;
    static std::mutex registry_mutex;
    static std::map<std::pair<int, int>, std::weak_ptr<PoolSlot>> registry;
    std::lock_guard<std::mutex> lk(registry_mutex);
    const auto key = std::make_pair(n, pool_group);
    auto found = registry.find(key);
    if (found != registry.end()) {
        if (auto live = found->second.lock()) return live;
    }
    // Creating and discarding engines must not retain expired registry nodes.
    for (auto it = registry.begin(); it != registry.end();) {
        if (it->second.expired()) it = registry.erase(it);
        else ++it;
    }
    auto fresh = std::make_shared<PoolSlot>(n);
    registry[key] = fresh;
    return fresh;
}

// Pools for module-level calls, which have no engine to belong to. The
// process owns them: a thread-owned pool would be destroyed while its
// thread exits, and joining worker threads from that teardown is not
// safe on every platform. Group zero also shares with default engines.
// One entry per distinct thread count, which is a handful at most.
inline std::shared_ptr<PoolSlot> module_pool(int n_threads) {
    static std::mutex mu;
    static std::map<int, std::shared_ptr<PoolSlot>> pools;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = pools[n_threads];
    if (!slot) slot = resolve_pool(n_threads, 0);
    return slot;
}

// The machine's thread count, for hosts without a calibration of their own.
inline int default_threads() {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    return 1;   // this build cannot start threads
#else
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#endif
}

// ---- Tools on label images -----------------------------------------------
//
// ``slot`` is the pool to run on; without one the kernel runs serially.

constexpr int DEFAULT_CONN = std::numeric_limits<int>::min();

// Connected components. ``PerLabel`` merges only pixels with the same nonzero
// value and reports each component's source value in ``sources``. The default
// connectivity is 2, or 1 for one-dimensional input.
template <bool PerLabel>
inline int32_t component_labels(const ArrayView& in, int32_t* out, int conn,
                                PoolSlot* slot, int n_threads,
                                std::vector<int32_t>* sources = nullptr) {
    const int ndim = in.ndim();
    if (ndim < 1) throw std::invalid_argument("cc_label: input must have at least one dimension");
    if (conn == DEFAULT_CONN) conn = std::min(2, ndim);
    if (conn < 1 || conn > ndim)
        throw std::invalid_argument("cc_label: conn must be in [1, ndim]");
    std::unique_lock<std::mutex> lock;
    if (slot) lock = std::unique_lock<std::mutex>(slot->mu);
    int32_t count = 0;
    if constexpr (PerLabel) {
        std::vector<int32_t> converted;
        const int32_t* src = in.as<int32_t>();
        if (in.dtype != DType::I32) {
            converted.resize(static_cast<size_t>(in.size()));
            copy_to_int32(in, converted.data(), "cc_label_per_label");
            src = converted.data();
        }
        count = slot ? cc_label_parallel_nd<int32_t, true>(
            src, out, in.shape, conn, slot->pool, n_threads, sources)
            : cc_label_per_label_nd(src, out, in.shape, conn, *sources);
    } else {
        dispatch_dtype("cc_label", in.dtype, [&](auto* tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            count = slot ? cc_label_parallel_nd<T>(in.as<T>(), out, in.shape, conn, slot->pool, n_threads)
                         : cc_label_nd(in.as<T>(), out, in.shape, conn);
        });
    }
    return count;
}

// The caller's value for each compact label 1..n_labels; entry 0 is background.
inline std::vector<int64_t> label_values(const ArrayView& source, const int32_t* compact, int32_t n_labels) {
    std::vector<int64_t> values(static_cast<size_t>(n_labels) + 1, 0);
    dispatch_dtype("label", source.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* src = source.as<T>();
        int32_t last = 0;
        for (int64_t i = 0, total = source.size(); i < total; ++i) {
            if (compact[i] == last) continue;
            last = compact[i];
            if (last) values[last] = static_cast<int64_t>(whole_label(src[i]));
        }
    });
    return values;
}

struct RegionProps {
    int32_t n_labels = 0;
    int ndim = 0;
    std::vector<int64_t> area;                // (n_labels,)
    std::vector<int64_t> bbox_min, bbox_max;  // (n_labels, ndim); max is exclusive
    std::vector<double> centroid;             // (n_labels, ndim)
};

// ``n_labels <= 0`` means the largest label present.
inline RegionProps region_properties(const ArrayView& in, int n_labels,
                                     PoolSlot* slot, int n_threads) {
    std::vector<int32_t> converted;
    const int32_t* labels = in.as<int32_t>();
    const int64_t total = in.size();
    if (in.dtype != DType::I32) {
        converted.resize(static_cast<size_t>(total));
        copy_to_int32(in, converted.data(), "regionprops");
        labels = converted.data();
    }
    RegionProps out;
    out.ndim = in.ndim();
    out.n_labels = std::max(0, n_labels);
    if (n_labels <= 0)
    {
        for (int64_t i = 0; i < total; ++i) out.n_labels = std::max(out.n_labels, labels[i]);
        check_table_size(out.n_labels, total, "compact the labels first (format_labels), or pass n_labels");
    }
    const size_t n = static_cast<size_t>(out.n_labels), nd = static_cast<size_t>(out.ndim);
    out.area.resize(n);
    out.bbox_min.resize(n * nd);
    out.bbox_max.resize(n * nd);
    out.centroid.resize(n * nd);
    std::unique_lock<std::mutex> lock;
    if (slot) {
        lock = std::unique_lock<std::mutex>(slot->mu);
        regionprops_nd_parallel(labels, out.n_labels, in.shape, out.area.data(), out.bbox_min.data(),
                                out.bbox_max.data(), out.centroid.data(), slot->pool, n_threads);
    } else {
        regionprops_nd(labels, out.n_labels, in.shape, out.area.data(), out.bbox_min.data(),
                       out.bbox_max.data(), out.centroid.data());
    }
    // The kernels accumulate coordinate sums.
    for (size_t i = 0; i < n; ++i)
        if (out.area[i] > 0)
            for (size_t d = 0; d < nd; ++d) out.centroid[i * nd + d] /= static_cast<double>(out.area[i]);
    return out;
}

// Binary spur cleanup; see delete_spurs.hpp for the parameters.
inline void binary_spurs(const ArrayView& mask, bool* out, int hole_threshold, int conn_kind,
                         int threshold, int max_iter, PoolSlot* slot, int n_threads) {
    validate_neighborhood_ndim(mask.ndim());
    if (mask.ndim() < 2) throw std::invalid_argument(
        "delete_spurs requires an array of ndim >= 2");
    std::unique_lock<std::mutex> lock;
    if (slot) lock = std::unique_lock<std::mutex>(slot->mu);
    dispatch_dtype("delete_spurs", mask.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if (slot) delete_spurs_nd<T>(mask.as<T>(), out, mask.shape, hole_threshold, conn_kind,
                                     threshold, max_iter, slot->pool, n_threads);
        else delete_spurs_nd<T>(mask.as<T>(), out, mask.shape, hole_threshold, conn_kind,
                                threshold, max_iter);
    });
}

// Label-aware spur removal, in place. Returns the number of removed pixels.
inline int64_t label_spurs(void* labels, DType dtype, const std::vector<int64_t>& shape,
                           int threshold, int max_iters, int n_threads, bool remove_thin,
                           std::shared_ptr<PoolSlot> slot = nullptr) {
    if (shape.empty()) throw std::invalid_argument("delete_spurs_labels requires ndim >= 1");
    int64_t total = 1;
    for (int64_t extent : shape) total *= extent;
    const int nt = total >= 8192 && max_iters != 0 ? std::max(1, n_threads) : 1;
    if (nt > 1 && !slot) slot = module_pool(nt);
    std::unique_lock<std::mutex> lock;
    if (nt > 1) lock = std::unique_lock<std::mutex>(slot->mu);
    int64_t removed = 0;
    dispatch_dtype("delete_spurs_labels", dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if constexpr (std::is_integral_v<T>)
            removed = delete_spurs_labels_nd_inplace<T>(static_cast<T*>(labels), shape, threshold,
                max_iters, nt > 1 ? &slot->pool : nullptr, nt, remove_thin);
    }, /*allow_float=*/false);
    return removed;
}

// Whether an array is a mask (nothing above 1) rather than a label image.
// Fractions truncate, as they do everywhere labels are read.
inline bool is_binary_mask(const ArrayView& in) {
    const int64_t total = in.size();
    bool binary = true;
    dispatch_dtype("delete_spurs", in.dtype, [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const T* src = in.as<T>();
        for (int64_t i = 0; i < total && binary; ++i) binary = src[i] < T{2};
    });
    return binary;
}

// Masks and label images follow different spur rules, with different
// defaults. This is what a caller may say; plan_spurs() settles the rest.
struct SpurOptions {
    static constexpr int UNSET = std::numeric_limits<int>::min();
    std::string kind = "auto";       // "binary", "labels", or decide from the values
    std::string mode = "cardinal";   // masks: count face neighbors, or "total" for all
    int hole_threshold = 5;          // masks: fill holes of up to this many pixels
    int threshold = UNSET;           // ndim for masks, 1 for labels
    int max_iter = -1;               // masks: rounds, or -1 to run to convergence
    int max_iters = UNSET;           // labels: rounds; otherwise max_iter, or 20 when that is -1
    bool remove_thin = false;        // labels: also remove one-pixel-wide bridges
};

struct SpurPlan {
    bool binary;
    int threshold, max_iter;
    int hole_threshold, conn_kind;   // masks
    bool remove_thin;                // labels
};

inline SpurPlan plan_spurs(const ArrayView& in, const SpurOptions& opt) {
    if (opt.kind != "auto" && opt.kind != "binary" && opt.kind != "labels")
        throw std::invalid_argument("kind must be 'auto', 'binary', or 'labels', got '" + opt.kind + "'");
    const bool unset = opt.threshold == SpurOptions::UNSET;
    if (opt.kind == "binary" || (opt.kind == "auto" && is_binary_mask(in))) {
        if (opt.mode != "cardinal" && opt.mode != "total")
            throw std::invalid_argument("mode must be 'cardinal' or 'total', got '" + opt.mode + "'");
        if (opt.remove_thin)
            throw std::invalid_argument("remove_thin only applies to kind='labels'");
        return {true, unset ? -1 : opt.threshold, opt.max_iter, opt.hole_threshold,
                opt.mode == "cardinal" ? 1 : in.ndim(), false};
    }
    const int rounds = opt.max_iters != SpurOptions::UNSET ? opt.max_iters
                     : opt.max_iter == -1 ? 20 : opt.max_iter;
    return {false, unset ? 1 : opt.threshold, rounds, 0, 0, opt.remove_thin};
}

// ---- Expansion, compaction, and distances --------------------------------

// The two expansions by name. Returns whether ``mode`` is the clean one.
inline bool is_clean_mode(const std::string& mode, const char* option = "mode") {
    if (mode == "clean") return true;
    if (mode == "standard") return false;
    throw std::invalid_argument(std::string(option) + " must be 'standard' or 'clean', got '" + mode + "'");
}

// How format_labels treats its input. The default maps 0 to background, or
// the minimum when that is negative.
struct FormatOptions {
    bool clean = false;        // split disjoint labels, drop small components
    int64_t min_area = 9;      // smallest component ``clean`` keeps
    bool despur = false;       // with ``clean``: remove spurs and thin bridges first
    bool ignore = false;       // 0 marks ignored pixels, 1 is background, cells start at 2
    bool first_seen = false;   // number in scan order instead of ascending order
    // Source value to treat as background. ``exact`` is false for a value no
    // integer label can equal; values above INT64_MAX set ``is_unsigned``.
    struct Marker {
        bool given = false, exact = true, is_unsigned = false;
        int64_t value = 0;
    } background;
};

struct FormatResult {
    int32_t n_labels = 0;      // largest value in the output
    int32_t n_removed = 0;     // components dropped by min_area
    bool had_disjoint = false; // some label had more than one component
};

// Every expansion runs through here. ``layout`` says which axes labels grow
// along. Labels end up in ``output``, or in bufs.lbl() without one, and
// distances in ``bufs``. ``input`` may be either of those two label buffers.
// ``final_shape`` is only for layouts that sweep every axis.
inline void expand_slices(const int32_t* input, int32_t* output, ExpandBuffers& bufs,
                          const SliceLayout& layout, ForkJoinPool& pool, int n_threads,
                          int p, bool clean, bool wrap, bool keep_distances,
                          std::vector<int64_t>* final_shape = nullptr) {
    const bool moved = !layout.swaps.empty();
    if (moved) {
        if (input != bufs.lbl()) {
            int64_t total = 1;
            for (int64_t extent : layout.shape) total *= extent;
            bufs.resize(total);
            std::memcpy(bufs.lbl(), input, static_cast<size_t>(total) * sizeof(int32_t));
        }
        bufs.gather_slices(layout, pool, n_threads);
        input = bufs.lbl();
    }
    // L1 sweeps the labels in place, so it can work in the caller's buffer.
    const bool direct = !clean && p == 1 && output && !moved;
    if (clean) expand_labels_clean_inplace(input, bufs, layout.shape, pool, n_threads, p, wrap,
                                           keep_distances, final_shape, layout.first_axis);
    else if (p == 2) expand_labels_inplace(input, bufs, layout.shape, pool, n_threads, wrap,
                                           keep_distances, final_shape, layout.first_axis);
    else expand_labels_lp<1>(input, direct ? output : bufs.lbl(), bufs, layout.shape, pool, n_threads,
                             wrap, keep_distances, layout.first_axis);
    if (moved) bufs.scatter_slices(layout, pool, n_threads, keep_distances);
    if (output && !direct && output != bufs.lbl())
        std::memcpy(output, bufs.lbl(), static_cast<size_t>(bufs.size()) * sizeof(int32_t));
}

// Voronoi expansion, label compaction, and the other label-image tools on one
// pool, with buffers that persist so the only per-call cost is the dispatch.
class ExpandEngine {
public:
    explicit ExpandEngine(int n_threads, int pool_group = 0)
        : n_threads_(std::max(1, n_threads)), pool_(resolve_pool(n_threads_, pool_group)) {}

    int n_threads() const { return n_threads_; }

    // Free the persistent scratch buffers (see ExpandBuffers::release).
    void release() {
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        bufs_.release();
    }

    int32_t connected_components(const ArrayView& in, int32_t* out, int conn = DEFAULT_CONN) {
        return component_labels<false>(in, out, conn, pool_.get(), n_threads_);
    }
    int32_t components_per_label(const ArrayView& in, int32_t* out, int conn,
                                 std::vector<int32_t>& sources) {
        return component_labels<true>(in, out, conn, pool_.get(), n_threads_, &sources);
    }
    RegionProps regionprops(const ArrayView& labels, int n_labels = 0) {
        return region_properties(labels, n_labels, pool_.get(), n_threads_);
    }
    void delete_spurs(const ArrayView& mask, bool* out, int hole_threshold = 5, int conn_kind = 1,
                      int threshold = -1, int max_iter = -1) {
        binary_spurs(mask, out, hole_threshold, conn_kind, threshold, max_iter, pool_.get(), n_threads_);
    }
    int64_t delete_spurs_labels(void* labels, DType dtype, const std::vector<int64_t>& shape,
                                int threshold = 1, int max_iters = 20, bool remove_thin = false) {
        return label_spurs(labels, dtype, shape, threshold, max_iters, n_threads_, remove_thin, pool_);
    }

    // Label spur cleanup under a plan from plan_spurs(). Identities are kept,
    // so a value outside int32 is an error rather than a reason to renumber.
    int64_t delete_spurs(const ArrayView& labels, int32_t* out, const SpurPlan& plan) {
        require_finite(labels);
        copy_to_int32(labels, out, "delete_spurs");
        return delete_spurs_labels(out, DType::I32, labels.shape, plan.threshold, plan.max_iter, plan.remove_thin);
    }
    void delete_spurs(const ArrayView& mask, bool* out, const SpurPlan& plan) {
        delete_spurs(mask, out, plan.hole_threshold, plan.conn_kind, plan.threshold, plan.max_iter);
    }

    // Voronoi expansion under the L_p metric: p=1 is the Saito-Toriwaki sweep,
    // p=2 the Felzenszwalb envelope. ``clean`` adds the sticky bridge and stub
    // barriers of expand_clean.hpp. Label identities are kept, so a value
    // outside int32 is an error rather than a reason to renumber. ``axes``
    // limits growth, and the clean mode's cleanup, to slices of the image.
    void expand_labels(const ArrayView& labels, int32_t* out, int p = 2, bool wrap = false,
                       bool clean = false, const AxisChoice& axes = {}) {
        check_metric_(p, "expand_labels");
        const SliceLayout layout = layout_(labels, axes);
        const int64_t total = labels.size();
        if (total == 0) return;
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        if (clean || p == 2) {
            bufs_.resize(total);
            cast_into_(labels, bufs_.lbl(), "expand_labels");
        } else {
            cast_into_(labels, out, "expand_labels");
        }
        expand_slices(clean || p == 2 ? bufs_.lbl() : out, out, bufs_, layout, pool_->pool,
                      n_threads_, p, clean, wrap, /*keep_distances=*/false);
    }

    // As expand_labels, and also the distance to the nearest label pixel
    // (Euclidean for p=2, L1 for p=1). Pixels of a slice without any label
    // stay 0, at the large finite distance that an image without labels gets.
    void expand_labels_with_dist(const ArrayView& labels, int32_t* out, double* dist,
                                 int p = 2, bool wrap = false, const AxisChoice& axes = {}) {
        check_metric_(p, "expand_labels_with_dist");
        const SliceLayout layout = layout_(labels, axes);
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        std::vector<int32_t> converted;
        sweep_(as_int32_(labels, converted, "expand_labels_with_dist"), out, layout, p, wrap);
        for (int64_t i = 0, total = labels.size(); i < total; ++i) dist[i] = distance_(i, p);
    }

    // Per-class minimum distance fields. ``class_of[u]`` is the class of label
    // ``u`` in 1..n_classes, or 0 to leave it out. ``out`` holds n_classes
    // images; image c-1 is the distance from each pixel to the nearest pixel
    // of any label in class c, or +inf when the class has none.
    void per_class_min_edt(const ArrayView& labels, const int32_t* class_of, int64_t n_class_of,
                           int n_classes, double* out, int p = 2, bool wrap = false) {
        check_metric_(p, "per_class_min_edt");
        if (n_classes < 1) throw std::invalid_argument("per_class_min_edt: n_classes must be >= 1");
        const int64_t total = labels.size();
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        std::vector<int32_t> converted, masked(static_cast<size_t>(total)), scratch(static_cast<size_t>(total));
        const int32_t* src = as_int32_(labels, converted, "per_class_min_edt");
        const SliceLayout layout(labels.shape);
        std::fill_n(out, static_cast<int64_t>(n_classes) * total, std::numeric_limits<double>::infinity());
        for (int c = 1; c <= n_classes; ++c) {
            const bool any = mask_seeds_(src, masked, [&](int32_t u) {
                return u > 0 && u < n_class_of && class_of[u] == c;
            });
            if (!any) continue;
            sweep_(masked.data(), scratch.data(), layout, p, wrap);
            double* field = out + static_cast<int64_t>(c - 1) * total;
            for (int64_t i = 0; i < total; ++i) field[i] = distance_(i, p);
        }
    }

    // out[a * n_labels + b] is the smallest distance between any pixel of
    // label a+1 and any pixel of label b+1. Missing labels give +inf.
    void pairwise_nearest_distance(const ArrayView& labels, int n_labels, double* out,
                                   int p = 2, bool wrap = false) {
        check_metric_(p, "pairwise_nearest_distance");
        if (n_labels < 1) throw std::invalid_argument(
            "pairwise_nearest_distance: n_labels must be >= 1");
        const int64_t total = labels.size();
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        std::vector<int32_t> converted, masked(static_cast<size_t>(total)), scratch(static_cast<size_t>(total));
        const int32_t* src = as_int32_(labels, converted, "pairwise_nearest_distance");
        const SliceLayout layout(labels.shape);
        std::fill_n(out, static_cast<int64_t>(n_labels) * n_labels, std::numeric_limits<double>::infinity());
        for (int i = 0; i < n_labels; ++i) out[static_cast<int64_t>(i) * n_labels + i] = 0.0;
        for (int32_t u = 1; u <= n_labels; ++u) {
            if (!mask_seeds_(src, masked, [u](int32_t v) { return v == u; })) continue;
            sweep_(masked.data(), scratch.data(), layout, p, wrap);
            double* row = out + static_cast<int64_t>(u - 1) * n_labels;
            for (int64_t i = 0; i < total; ++i) {
                const int32_t v = src[i];
                if (v <= 0 || v == u || v > n_labels) continue;
                row[v - 1] = std::min(row[v - 1], distance_(i, p));
            }
        }
    }

    // Compact labels to background 0 and cells 1..N; see FormatOptions.
    //
    // Ascending numbering builds in parallel. First-seen numbering matches
    // fastremap.renumber bit for bit and is about half as fast, because a
    // label is only known to be new on its first encounter.
    FormatResult format_labels(const ArrayView& labels, int32_t* out, const FormatOptions& opt = {}) {
        const int64_t total = labels.size();
        FormatResult result;
        std::vector<int32_t> codes;
        std::vector<uint8_t> ignored;
        ArrayView in = labels;
        if (opt.ignore && opt.background.given && !(opt.background.exact && opt.background.value == 1))
            throw std::invalid_argument("ignore=True requires background=1 or None");
        if (opt.ignore || (opt.background.given && !zero_is_default_(labels, opt.background))) {
            // Rank the cells from their source values, so markers outside
            // int32 and negative foreground labels both survive.
            require_finite(labels);
            codes.resize(static_cast<size_t>(total));
            if (opt.ignore) ignored.resize(static_cast<size_t>(total));
            dispatch_dtype("format_labels", labels.dtype, [&](auto* tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                const T* src = labels.as<T>();
                if (opt.ignore) {
                    rank_codes(src, total, codes.data(), [](T v) { return v != T{0} && v != T{1}; });
                    for (int64_t i = 0; i < total; ++i) ignored[i] = whole_label(src[i]) == T{0};
                } else {
                    rank_codes(src, total, codes.data(), [&](T v) { return !equals_(v, opt.background); });
                }
            });
            in.data = codes.data();
            in.dtype = DType::I32;
        }
        result.n_labels = compact_(in, out, opt.first_seen);
        if (opt.clean && result.n_labels) {
            if (opt.despur) delete_spurs_labels(out, DType::I32, in.shape, 1, 20, true);
            std::vector<int32_t> components(static_cast<size_t>(total)), sources;
            ArrayView current{out, DType::I32, in.shape};
            const int32_t n = components_per_label(current, components.data(), in.ndim(), sources);
            std::vector<int64_t> area(static_cast<size_t>(n) + 1, 0);
            for (int32_t c : components) ++area[c];
            for (int32_t c = 1; c <= n; ++c) result.n_removed += area[c] < opt.min_area;
            std::sort(sources.begin(), sources.end());
            result.had_disjoint = std::adjacent_find(sources.begin(), sources.end()) != sources.end();
            for (int32_t& c : components) if (area[c] < opt.min_area) c = 0;
            current.data = components.data();
            // Clean output keeps component scan order.
            result.n_labels = compact_(current, out, /*first_seen=*/true);
        }
        if (opt.ignore) {
            for (int64_t i = 0; i < total; ++i) out[i] = ignored[i] ? 0 : out[i] + 1;
            ++result.n_labels;
        }
        return result;
    }

    // Give each separate piece of a label a number, as label() does before it
    // colors. ``sources[piece]`` is the label it came from, entry 0 background.
    int32_t split_labels(const ArrayView& in, int32_t* out, bool wrap, std::vector<int64_t>& sources) {
        validate_neighborhood_ndim(in.ndim());
        const int32_t n = compact_(in, out, /*first_seen=*/false);
        sources = label_values(in, out, n);
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        LabelRuns runs(out, in.shape, pool_->pool, n_threads_);
        runs.find();
        const int32_t pieces = runs.split(n, wrap, &sources);
        runs.write();
        return pieces;
    }

private:
    static void check_metric_(int p, const char* name) {
        if (p != 1 && p != 2) throw std::invalid_argument(std::string(name) + ": p must be 1 or 2");
    }

    static SliceLayout layout_(const ArrayView& labels, const AxisChoice& axes) {
        return SliceLayout(labels.shape, axes.resolve(labels.ndim(), "axes", "exclude_axes"));
    }

    template <typename T>
    static bool equals_(T v, const FormatOptions::Marker& m) {
        if (!m.exact) return false;
        if constexpr (std::is_floating_point_v<T>)
            return m.is_unsigned ? v == static_cast<T>(static_cast<uint64_t>(m.value))
                                 : v == static_cast<T>(m.value);
        else if constexpr (std::is_signed_v<T>) return !m.is_unsigned && static_cast<int64_t>(v) == m.value;
        else return (m.is_unsigned || m.value >= 0) && static_cast<uint64_t>(v) == static_cast<uint64_t>(m.value);
    }

    // background=0 on nonnegative input is what the default already does.
    static bool zero_is_default_(const ArrayView& in, const FormatOptions::Marker& m) {
        if (!m.exact || m.is_unsigned || m.value != 0) return false;
        bool nonnegative = true;
        dispatch_dtype("format_labels", in.dtype, [&](auto* tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            if constexpr (std::is_signed_v<T> || std::is_floating_point_v<T>) {
                const T* src = in.as<T>();
                for (int64_t i = 0, n = in.size(); i < n && nonnegative; ++i) nonnegative = src[i] >= T{0};
            }
        });
        return nonnegative;
    }

    int32_t compact_(const ArrayView& in, int32_t* out, bool first_seen) {
        const int64_t total = in.size();
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        bool fits = true;
        int32_t n_labels = -1;
        dispatch_dtype("format_labels", in.dtype, [&](auto* tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            if constexpr (std::is_integral_v<T> && sizeof(T) == 1) {
                if (!first_seen && n_threads_ > 1 && total >= detail::FORMAT_LABELS_SERIAL_THRESHOLD) {
                    n_labels = format_byte_labels(in.as<T>(), out, total, pool_->pool, n_threads_);
                    return;
                }
            }
            fits = cast_to_int32<T>(in.as<T>(), out, total, pool_->pool, n_threads_);
        });
        if (n_labels >= 0) return n_labels;
        if (!fits) {
            const auto codes = compact_wide_labels(in);
            std::copy(codes.begin(), codes.end(), out);
        }
        return first_seen ? format_labels_inplace_first_seen(out, total, pool_->pool, n_threads_)
                          : format_labels_inplace(out, total, pool_->pool, n_threads_);
    }

    // The rest run with the engine lock held.

    // Range-checked parallel cast of the caller's array into ``dst``.
    void cast_into_(const ArrayView& in, int32_t* dst, const char* api_name) {
        bool fits = true;
        dispatch_dtype(api_name, in.dtype, [&](auto* tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            fits = cast_to_int32<T>(in.as<T>(), dst, in.size(), pool_->pool, n_threads_);
        });
        if (!fits) throw_label_overflow(api_name);
    }

    static const int32_t* as_int32_(const ArrayView& in, std::vector<int32_t>& storage, const char* name) {
        if (in.dtype == DType::I32) return in.as<int32_t>();
        storage.resize(static_cast<size_t>(in.size()));
        copy_to_int32(in, storage.data(), name);
        return storage.data();
    }

    void sweep_(const int32_t* src, int32_t* out, const SliceLayout& layout, int p, bool wrap) {
        expand_slices(src, out, bufs_, layout, pool_->pool, n_threads_, p, /*clean=*/false, wrap,
                      /*keep_distances=*/true);
    }

    // Distance left by the last sweep_. L2 sweeps keep squared distances.
    double distance_(int64_t i, int p) {
        return p == 2 ? std::sqrt(bufs_.distance_at(i)) : static_cast<double>(bufs_.dist()[i]);
    }

    template <typename Keep>
    static bool mask_seeds_(const int32_t* src, std::vector<int32_t>& masked, Keep keep) {
        bool any = false;
        for (size_t i = 0; i < masked.size(); ++i) {
            const bool on = keep(src[i]);
            masked[i] = on ? src[i] : 0;
            any |= on;
        }
        return any;
    }

    int n_threads_;
    std::shared_ptr<PoolSlot> pool_;
    ExpandBuffers bufs_;
};

// ---- Coloring ------------------------------------------------------------

inline int64_t ipow2_ge(int64_t v) {
    int64_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Minimum hashtable capacity for the find_pairs scan. Below this the
// power-of-two rounding gives degenerate sizes that hurt insert
// throughput on tiny graphs; the cost of overshooting is just a few
// hundred bytes per worker.
constexpr int64_t MIN_HT_SIZE = 16;

// Shared perceptual default for ordinary and prepared coloring. Additional
// colors have zero preference unless the caller provides a complete palette.
inline std::vector<double> default_palette(int n_colors) {
    std::vector<double> values(static_cast<size_t>(n_colors + 1) * (n_colors + 1), 0.0);
    constexpr double defaults[5][5] = {
        {0, 0, 0, 0, 0}, {0, 0, 52, 104.74, 133.36},
        {0, 52, 0, 56.28, 100.98}, {0, 104.74, 56.28, 0, 62.58},
        {0, 133.36, 100.98, 62.58, 0}};
    for (int i = 0; i < std::min(n_colors + 1, 5); ++i)
        for (int j = 0; j < std::min(n_colors + 1, 5); ++j)
            values[i * (n_colors + 1) + j] = defaults[i][j];
    return values;
}

// An owned snapshot: subsequent engine calls cannot invalidate this data.
// Bindings expose metadata and coloring, never writable arrays.
struct PreparedRaster {
    std::vector<int64_t> shape;
    using RenderLabels = std::variant<std::vector<uint8_t>, std::vector<uint16_t>,
                                      std::vector<int32_t>>;
    RenderLabels render_labels;
    std::vector<size_t> render_positions;
    bool sparse_render = false;
    std::vector<int32_t> indptr, indices, src, dst;
    std::vector<int32_t> soft_indptr, soft_indices;
    std::vector<double> edge_weights;
    std::vector<float> soft_weights;
    int32_t n_vertices = 0;
    int weight_objective = 0;
    bool wrap = false, ready = false;
    void allocate_render(size_t total, int32_t labels) {
        if (labels <= UINT8_MAX) render_labels.emplace<std::vector<uint8_t>>(total, 0);
        else if (labels <= UINT16_MAX) render_labels.emplace<std::vector<uint16_t>>(total, 0);
        else render_labels.emplace<std::vector<int32_t>>(total, 0);
    }
    size_t nbytes() const {
        const size_t raster_bytes = std::visit([](const auto& values) {
            return values.size() * sizeof(typename std::decay_t<decltype(values)>::value_type);
        }, render_labels);
        return raster_bytes + sizeof(size_t) * render_positions.size() + sizeof(int64_t) * shape.size() + sizeof(int32_t) *
            (indptr.size() + indices.size() + src.size() +
             dst.size() + soft_indptr.size() + soft_indices.size()) +
            sizeof(double) * edge_weights.size() + sizeof(float) * soft_weights.size();
    }
};

// Everything ``Solver::label`` can be told. The defaults here are the
// package's defaults: bindings take them from this struct, never restate them.
struct LabelOptions {
    int n_colors = 4;              // color target; grows when the graph needs more
    int max_depth = 30;            // 1: no more than n or a clique needs; above: as many as needed
    int rand_period = 10;
    int conn = 1;                  // hard adjacency: 1 (faces) to ndim (corners)
    int p = 2;                     // expansion metric: 1 (L1) or 2 (L2)
    bool format_input = true;      // compact labels first; false needs 1..N already
    bool expand = true;            // Voronoi-expand before finding neighbors
    std::string expand_mode = "clean";   // or "standard"
    // Axes to grow along, by default all. Each slice along the others grows,
    // and is cleaned, on its own. Contacts still count along every axis.
    AxisChoice expand_axes;
    int color_mode = -1;           // search on one thread (0), all (1), or as pays (-1)
    bool wrap = false;             // periodic boundaries
    bool first_seen = false;       // number cells in scan order
    // Treat separate pieces of one label as separate cells; pixels that meet at
    // a corner are one piece. This is only for the image: a call that refers to
    // cells by label (a table without an image, ``previous``, ``track_labels``,
    // or explicit edges) keeps labels whole.
    bool split = true;
    int weight_objective = 0;      // 1 maximize, -1 minimize boundary contrast
    int weight_mode = static_cast<int>(ReduceMode::Min);
    const double* de_table = nullptr;    // (n_colors + 1)^2 finite values
    EdgeList extra_edges;          // hard constraints between label numbers (1..N)
    EdgeList soft_extra_edges;     // preferences; replaces the automatic soft kernel
    PreviousColors previous;       // keep these colors, by input label, where possible
    bool track_labels = false;     // record last_sources(); ``previous`` implies it
    int connect_radius = 1;
    int min_contact = 1;           // drop hard pairs touching at fewer pixel pairs
    int soft_conn = 2;             // automatic soft kernel; 0 turns it off
    int soft_radius = 2;
    bool clean_mask = false;       // show pixels the clean expansion removed as 0
    // For expand_mode "standard" only; "clean" already removes spurs.
    int despur_iters = 0;
    bool despur_remove_thin = false;
    bool capture_stages = false;   // record timings for last_stages()
    bool retain_layout = true;     // test hook: allow the transposed 2D layout
};

// Names accepted for the two weighting options. Unknown names fall back to
// the default, as they always have.
inline int parse_weight_objective(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
    if (name == "max" || name == "max_contrast" || name == "sharp") return 1;
    if (name == "min" || name == "min_contrast" || name == "soft") return -1;
    return 0;
}
inline int parse_weight_mode(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
    static const std::map<std::string, ReduceMode> modes = {
        {"off", ReduceMode::Off}, {"min", ReduceMode::Min}, {"max", ReduceMode::Max},
        {"mean", ReduceMode::Mean}, {"count", ReduceMode::Count},
        {"harmonic", ReduceMode::Harmonic}, {"mean_inv", ReduceMode::MeanInv},
        {"meaninv", ReduceMode::MeanInv}};
    const auto found = modes.find(name);
    return static_cast<int>(found == modes.end() ? ReduceMode::Min : found->second);
}

inline void validate_palette(const double* values, int n_colors) {
    const int64_t n = static_cast<int64_t>(n_colors + 1) * (n_colors + 1);
    for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(values[i]))
            throw std::invalid_argument("de_table must contain finite values");
}

// ``stage(name)`` records the milliseconds since the previous call.
class StageClock {
public:
    StageClock(bool enabled, std::vector<std::pair<std::string, double>>& log)
        : log_(enabled ? &log : nullptr), last_(std::chrono::steady_clock::now()) {}
    void operator()(const char* name) {
        if (!log_) return;
        const auto now = std::chrono::steady_clock::now();
        log_->emplace_back(name, std::chrono::duration<double, std::milli>(now - last_).count());
        last_ = now;
    }

private:
    std::vector<std::pair<std::string, double>>* log_;
    std::chrono::steady_clock::time_point last_;
};

// Solver: end-to-end ncolor.label equivalent in C++. Owns a thread pool +
// the scratch buffers for cast / format_labels / expand / connect / CSR
// build / coloring / apply_lut.
class Solver {
public:
    explicit Solver(int n_threads, int pool_group = 0)
        : n_threads_(std::max(1, n_threads)),
          pool_(resolve_pool(n_threads_, pool_group)) {}

    int n_threads() const { return n_threads_; }

    // Free every persistent scratch buffer. The engine keeps the working
    // set of the largest image it has processed (roughly 22 bytes per
    // pixel) alive between calls so repeated same-shape calls never
    // allocate; after a single whole-slide image that is gigabytes. The
    // next call reallocates as needed. Accessor state (last LUT, stage
    // timings, conflict count) is reset too.
    void release() {
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        expand_bufs_.release();
        drop_(bg_mask_); drop_(partials_); drop_(seen_);
        drop_(src_idx_); drop_(dst_idx_);
        drop_(indptr_); drop_(indices_); drop_(edge_weights_);
        drop_(soft_indptr_); drop_(soft_indices_); drop_(soft_weights_);
        drop_(colors_); drop_(lut_); drop_(lut_lbl_); drop_(orig_labels_);
        drop_(sources_);
        drop_(despur_face_count_);
        drop_(fp_ht_buf_); drop_(fp_primary_buf_); drop_(fp_counts_buf_);
        drop_(fp_dual_ht_bufs_); drop_(fused_soft_pairs_);
        drop_(last_stages_);
        last_n_conflicts_ = 0;
        n_soft_violations_last_ = 0.0;
        lut_.assign(1, 0);
    }

    // Results of the most recent label(), color_prepared(), or color_graph().
    // Copies, because another thread may be using the engine.
    std::vector<std::pair<std::string, double>> last_stages() const { return locked_(last_stages_); }
    // Color of each vertex by number; entry 0 is background. For label() the
    // numbers are the compacted labels 1..N.
    std::vector<uint8_t> last_lut() const { return locked_(lut_); }
    // The input's own value for each of those numbers, after a label() call
    // with ``track_labels`` or ``previous``. Entry 0 is background.
    std::vector<int64_t> last_sources() const { return locked_(sources_); }
    // The two combined: the color of each label by its input value, ready to
    // use as a lookup table or as the next frame's ``previous``.
    std::vector<uint8_t> last_colors_by_label() const {
        std::lock_guard<std::mutex> lock(pool_->mu);
        if (sources_.size() != lut_.size())
            throw std::invalid_argument("colors by label need track_labels");
        const auto range = std::minmax_element(sources_.begin(), sources_.end());
        if (sources_.empty()) return {};
        if (*range.first < 0 || *range.second > (int64_t{1} << 28))
            throw std::overflow_error("labels are negative or too large for a table; compact them first");
        std::vector<uint8_t> out(static_cast<size_t>(*range.second) + 1, 0);
        for (size_t i = 1; i < lut_.size(); ++i) out[static_cast<size_t>(sources_[i])] = lut_[i];
        return out;
    }
    int last_n_conflicts() const { return locked_(last_n_conflicts_); }
    double last_n_soft_violations() const { return locked_(n_soft_violations_last_); }
    std::vector<std::pair<int32_t, int32_t>> last_soft_pairs() const { return locked_(fused_soft_pairs_); }

    // Unique (lo, hi) pairs of adjacent labels under connectivity ``conn``
    // (1..ndim), in terms of the input's own label values.
    std::vector<std::pair<int32_t, int32_t>> connect(const ArrayView& mask, int conn = 1,
                                                     bool wrap = false) {
        const int ndim = mask.ndim();
        validate_neighborhood_ndim(ndim);
        if (ndim < 2) throw std::invalid_argument("connect expects a label image with ndim >= 2");
        if (conn < 1 || conn > ndim) throw std::invalid_argument("connect: conn must be in [1, ndim]");
        const int64_t total = mask.size();
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        // Read int32 directly. Other dtypes use the checked conversion;
        // adjacency needs neither a background mask nor a copy.
        const int32_t* labels = mask.as<int32_t>();
        if (mask.dtype != DType::I32) {
            expand_bufs_.resize(total);
            int32_t* converted = expand_bufs_.lbl();
            bool fits = true;
            dispatch_dtype("connect", mask.dtype, [&](auto* tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                fits = cast_to_int32<T>(mask.as<T>(), converted, total, pool_->pool, n_threads_);
            });
            if (!fits) throw_label_overflow("connect");
            labels = converted;
        }
        const int32_t max_label = parallel_max_label_(labels, total);
        const int32_t n_labels = distinct_labels_(labels, total, max_label);
        return find_pairs_(labels, mask.shape, conn, wrap, n_labels);
    }

    // Color a label image. ``out`` receives one color per pixel, 0 where the
    // input is background; null skips that for callers who only want the
    // lookup tables. Returns the number of colors used.
    //
    // With ``prepared`` the graph is built and stored there instead of being
    // colored, and ``out`` is not touched; see color_prepared().
    //
    // A wide input holding a value outside int32 is compacted first. That is
    // rare, so it is handled off the fast path.
    int label(const ArrayView& mask, const LabelOptions& opt, uint8_t* out_ptr,
              PreparedRaster* prepared = nullptr) {
        bool fits = true;
        const int used = label_(mask, mask, opt, out_ptr, prepared, fits);
        if (fits) return used;
        const std::vector<int32_t> codes = compact_wide_labels(mask);
        return label_({codes.data(), DType::I32, mask.shape}, mask, opt, out_ptr, prepared, fits);
    }

    // The coloring of a prepared snapshot. ``out`` may be null to update only
    // the lookup table.
    int color_prepared(const PreparedRaster& prepared, uint8_t* output, int n_colors = 4,
                       int max_depth = 30, const double* de_table = nullptr) {
        if (!prepared.ready) throw std::invalid_argument("prepared labels are not initialized");
        validate_coloring_budget(n_colors, max_depth);
        if (de_table) validate_palette(de_table, n_colors);
        std::vector<double> palette;
        if (de_table) palette.assign(de_table, de_table + static_cast<size_t>(n_colors + 1) * (n_colors + 1));
        else if (prepared.weight_objective != 0) palette = default_palette(n_colors);
        std::lock_guard<std::mutex> lock(pool_->mu);
        int used = 0;
        last_stages_.clear();
        last_n_conflicts_ = 0;
        n_soft_violations_last_ = 0;
        fused_soft_pairs_.clear();
        sources_.clear();
        const int32_t N = prepared.n_vertices;
        if (N > 0) {
            // Keep topology in the snapshot. Only the coloring belongs
            // to the engine, allowing concurrent readers.
            const bool weighted = prepared.weight_objective != 0;
            used = pick_(N, n_colors, max_depth, 10, -1,
                prepared.edge_weights.empty() ? nullptr : prepared.edge_weights.data(),
                palette.empty() ? nullptr : palette.data(), prepared.weight_objective,
                prepared.indptr, prepared.indices, prepared.src, prepared.dst);
            if (!prepared.soft_indices.empty()) {
                n_soft_violations_last_ = settle_(N, prepared.indptr, prepared.indices,
                    prepared.soft_indptr, prepared.soft_indices, prepared.soft_weights,
                    weighted ? used : std::max(used, n_colors), !weighted);
                used = densify_colors(colors_, N);
            }
        }
        lut_.assign(static_cast<size_t>(N) + 1, 0);
        for (int32_t i = 0; i < N; ++i) lut_[i + 1] = colors_[i];
        if (output && prepared.sparse_render) {
            size_t total = 1;
            for (int64_t extent : prepared.shape) total *= static_cast<size_t>(extent);
            std::fill_n(output, total, uint8_t{0});
        }
        if (output) std::visit([&](const auto& render_labels) {
            const size_t serial_limit = prepared.sparse_render ? 1024 : 8192;
            const size_t chunks = n_threads_ <= 1 || render_labels.size() < serial_limit
                ? 0 : static_cast<size_t>(n_threads_) * DISPATCH_CHUNKS_PER_THREAD;
            // Zero chunks uses the dispatcher's direct-call path. Size
            // sparse maps by foreground entries, not image extent.
            // Scattered writes need parallelism sooner than dense writes.
            dispatch_parallel(pool_->pool, render_labels.size(), chunks,
                [&](size_t begin, size_t end) {
                    if (prepared.sparse_render) {
                        for (size_t i = begin; i < end; ++i)
                            output[prepared.render_positions[i]] = lut_[render_labels[i]];
                    } else {
                        for (size_t i = begin; i < end; ++i)
                            output[i] = lut_[render_labels[i]];
                    }
                });
        }, prepared.render_labels);
        return used;
    }

    // Color an arbitrary graph, running the same picker ``label`` runs on the
    // pixel-adjacency graph. ``edges`` are 0-indexed vertex pairs.
    // ``soft_edges`` should differ in color when possible but do not constrain
    // the hard coloring. Both lists are normalized to (lo, hi), sorted, and
    // de-duplicated, so a symmetric edge list is accepted without double
    // counting. Self-loops and out-of-range endpoints are dropped, so a
    // geometry front end can pass its raw candidate pairs.
    //
    // ``out`` receives ``n_vertices`` colors in 1..n_used; isolated vertices
    // get color 1. Returns n_used.
    int color_graph(const EdgeList& edges, int32_t N, uint8_t* out_ptr, int n_colors = 4,
                    int max_depth = 30, const EdgeList& soft_edges = {}, int rand_period = 10,
                    int color_mode = -1, bool capture_stages = false,
                    const PreviousColors& previous = {}) {
        if (N < 0) throw std::invalid_argument("color_graph: n_vertices must be >= 0");
        validate_coloring_budget(n_colors, max_depth);

        std::vector<std::pair<int32_t, int32_t>> hard, soft;
        clean_pairs_(edges, N, [](int32_t v) { return v; }, hard);
        clean_pairs_(soft_edges, N, [](int32_t v) { return v; }, soft);
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        const int n_used = color_pairs_(hard, soft, N, n_colors, max_depth, rand_period, color_mode,
                                        capture_stages, previous);
        if (N > 0) std::memcpy(out_ptr, colors_.data(), static_cast<size_t>(N));
        return n_used;
    }

    // The last stages of label() for a host that finds the contacts itself,
    // such as a GPU. ``labels`` lists every label in the image in ascending
    // order. ``hard`` and ``soft`` pair those labels up; either may repeat a
    // pair, and soft pairs that are also hard are ignored. The result is the
    // one label() gives for the same contacts: read it from last_lut(),
    // last_sources(), and last_colors_by_label().
    int color_contacts(const int32_t* labels, int32_t n_labels, const EdgeList& hard_pairs,
                       const EdgeList& soft_pairs, const LabelOptions& opt = {}) {
        validate_coloring_budget(opt.n_colors, opt.max_depth);
        for (int32_t i = 0; i < n_labels; ++i)
            if (labels[i] < 1 || (i && labels[i] <= labels[i - 1]))
                throw std::invalid_argument("color_contacts: labels must be positive and ascending");
        const bool dense = n_labels == 0 || labels[n_labels - 1] == n_labels;
        auto vertex = [&](int32_t label) {
            if (dense) return label - 1;
            const int32_t* at = std::lower_bound(labels, labels + n_labels, label);
            return at != labels + n_labels && *at == label ? static_cast<int32_t>(at - labels) : -1;
        };
        std::vector<std::pair<int32_t, int32_t>> hard, candidates, soft;
        clean_pairs_(hard_pairs, n_labels, vertex, hard);
        clean_pairs_(soft_pairs, n_labels, vertex, candidates);
        std::set_difference(candidates.begin(), candidates.end(), hard.begin(), hard.end(),
                            std::back_inserter(soft));
        std::vector<uint8_t> earlier;
        if (opt.previous.given)
            for (int32_t i = 0; i < n_labels; ++i) earlier.push_back(opt.previous.of(labels[i]));
        std::lock_guard<std::mutex> engine_lock(pool_->mu);
        const int n_used = color_pairs_(hard, soft, n_labels, opt.n_colors, opt.max_depth, opt.rand_period,
                                        opt.color_mode, opt.capture_stages,
                                        {earlier.data(), n_labels, opt.previous.given});
        sources_.assign(1, 0);
        sources_.insert(sources_.end(), labels, labels + n_labels);
        return n_used;
    }

private:
    // Orient each valid pair (lo, hi), then sort and drop repeats.
    template <typename Vertex>
    static void clean_pairs_(const EdgeList& edges, int32_t N, Vertex vertex,
                             std::vector<std::pair<int32_t, int32_t>>& out) {
        out.clear();
        out.reserve(static_cast<size_t>(edges.count));
        for (int64_t i = 0; i < edges.count; ++i) {
            const int32_t a = vertex(edges.data[2 * i]), b = vertex(edges.data[2 * i + 1]);
            if (a < 0 || b < 0 || a >= N || b >= N || a == b) continue;
            out.emplace_back(std::min(a, b), std::max(a, b));
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

    // Color clean 0-indexed pairs into colors_ and lut_.
    int color_pairs_(const std::vector<std::pair<int32_t, int32_t>>& hard,
                     const std::vector<std::pair<int32_t, int32_t>>& soft, int32_t N,
                     int n_colors, int max_depth, int rand_period, int color_mode, bool capture_stages,
                     const PreviousColors& previous) {
        StageClock stage(capture_stages, last_stages_);
        int n_used = 0;
        last_stages_.clear();
        sources_.clear();
        fused_soft_pairs_.clear();
        last_n_conflicts_ = 0;
        n_soft_violations_last_ = 0.0;
        lut_.assign(1, 0);
        if (N > 0) {
            const int32_t M = static_cast<int32_t>(hard.size());
            src_idx_.resize(static_cast<size_t>(M));
            dst_idx_.resize(static_cast<size_t>(M));
            for (int32_t i = 0; i < M; ++i) {
                src_idx_[i] = hard[i].first;
                dst_idx_[i] = hard[i].second;
            }
            stage("edges");

            build_csr_from_pairs(src_idx_.data(), dst_idx_.data(),
                                             N, M, indptr_, indices_);
            stage("build_csr");

            const bool kept = previous.given && keep_colors_(N, n_colors, previous, /*by_vertex=*/true);
            n_used = kept ? palette_size_(N)
                : solve_coloring_(N, n_colors, max_depth, rand_period,
                                  color_mode);
            stage("color");

            if (!soft.empty() && n_used > 0) {
                // build_soft_csr indexes from 1 (it consumes label IDs
                // in label()); shift our 0-indexed vertices to match.
                std::vector<int32_t> soft_flat;
                soft_flat.reserve(2 * soft.size());
                for (auto& pr : soft) {
                    soft_flat.push_back(pr.first + 1);
                    soft_flat.push_back(pr.second + 1);
                }
                const int32_t n_soft =
                    static_cast<int32_t>(soft_flat.size() / 2);
                if (n_soft > 0) {
                    build_soft_csr(
                        N, n_soft, soft_flat.data(), /*weights_in=*/nullptr,
                        soft_indptr_, soft_indices_, soft_weights_);
                    compute_triangle_weights(
                        N, soft_indptr_.data(), soft_indices_.data(),
                        soft_weights_);
                    n_soft_violations_last_ = settle_soft_(N, n_used, n_colors, kept);
                    n_used = kept ? palette_size_(N) : densify_colors(colors_, N);
                }
                stage("soft_search");
            }

            lut_.assign(static_cast<size_t>(N) + 1, 0);
            for (int32_t i = 0; i < N; ++i) lut_[i + 1] = colors_[i];
        }
        return n_used;
    }

    // Improve colors_ on the soft graph, with all the colors asked for. Kept
    // colors only move where that helps at once, so they never start over.
    // Neither do weighted ones, which also stay with the colors they use.
    double settle_soft_(int32_t N, int n_used, int n_colors, bool kept, bool weighted = false) {
        return settle_(N, indptr_, indices_, soft_indptr_, soft_indices_, soft_weights_,
                       weighted && !kept ? n_used : std::max(n_used, n_colors), !kept && !weighted);
    }

    // Color a graph into colors_, in blocks if it is large; see blocks.hpp.
    // Colors chosen for contrast depend on all that were chosen before, and
    // ``max_depth`` 1 limits their number for the graph as a whole.
    int pick_(int32_t N, int n_colors, int max_depth, int rand_period, int color_mode,
              const double* edge_weights, const double* de_table, int weight_obj,
              const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
              const std::vector<int32_t>& src, const std::vector<int32_t>& dst) {
        if (weight_obj == 0 && max_depth > 1) if (const BlockPlan plan = plan_blocks({{indptr, indices}}, N, pool_->pool)) {
            last_n_conflicts_ = 0;
            if (const int used = pick_coloring_in_blocks(plan, n_colors, max_depth, rand_period,
                                                         indptr, indices, colors_, pool_->pool)) return used;
        }
        return pick_coloring(N, static_cast<int32_t>(src.size()), n_colors, max_depth, rand_period, color_mode,
                             edge_weights, de_table, weight_obj, indptr, indices, src, dst,
                             colors_, last_n_conflicts_, pool_->pool);
    }

    // Improve what pick_() colored, in blocks if the graph is large. Cells that
    // nearly touch belong in one block too, so these are not the same blocks.
    // ``fresh`` is false for colors that were not free to choose.
    double settle_(int32_t N, const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
                   const std::vector<int32_t>& soft_indptr, const std::vector<int32_t>& soft_indices,
                   const std::vector<float>& soft_weights, int n_colors, bool fresh) {
        if (fresh)
            if (const BlockPlan plan = plan_blocks({{indptr, indices}, {soft_indptr, soft_indices}}, N, pool_->pool))
                return settle_soft_edges_in_blocks(plan, colors_, indptr, indices, soft_indptr, soft_indices,
                                                   soft_weights, n_colors, pool_->pool);
        return settle_soft_edges(colors_, N, indptr, indices, soft_indptr, soft_indices, soft_weights,
                                 n_colors, pool_->pool, fresh);
    }

    // Fill colors_ from ``previous`` and repair it. False if that failed.
    bool keep_colors_(int32_t N, int n_colors, const PreviousColors& previous, bool by_vertex = false) {
        colors_.assign(static_cast<size_t>(N), 0);
        int palette = n_colors;
        for (int32_t v = 0; v < N; ++v) {
            colors_[v] = previous.of(by_vertex ? v : sources_[static_cast<size_t>(v) + 1]);
            palette = std::max<int>(palette, colors_[v]);
        }
        last_n_conflicts_ = 0;
        return keep_coloring(indptr_.data(), indices_.data(), N, palette, colors_);
    }

    // The largest color in use.
    int palette_size_(int32_t N) const {
        return N > 0 ? *std::max_element(colors_.begin(), colors_.begin() + N) : 0;
    }

    // ``source`` is the caller's image, and ``mask`` the same or its int32 codes.
    int label_(const ArrayView& mask, const ArrayView& source, const LabelOptions& opt,
               uint8_t* out_ptr, PreparedRaster* prepared, bool& fits) {
        const int n_colors = opt.n_colors, max_depth = opt.max_depth, rand_period = opt.rand_period;
        const int p = opt.p, color_mode = opt.color_mode, connect_radius = opt.connect_radius;
        const int weight_objective = opt.weight_objective, weight_mode = opt.weight_mode;
        const int despur_iters = opt.despur_iters, min_contact = opt.min_contact;
        const bool format_input = opt.format_input, expand = opt.expand, wrap = opt.wrap;
        const bool first_seen = opt.first_seen, clean_mask = opt.clean_mask;
        const bool despur_remove_thin = opt.despur_remove_thin, retain_layout = opt.retain_layout;
        const bool clean = expand && is_clean_mode(opt.expand_mode, "expand_mode");
        // Explicit soft edges replace the automatic kernel.
        const int32_t n_soft = opt.soft_extra_edges.count, n_extra = opt.extra_edges.count;
        const int32_t* soft_ptr = opt.soft_extra_edges.data;
        const int32_t* extra_ptr = opt.extra_edges.data;
        int conn = opt.conn;
        int soft_conn = opt.soft_extra_edges.given ? 0 : opt.soft_conn;
        int soft_radius = opt.soft_extra_edges.given ? 0 : opt.soft_radius;

        validate_coloring_budget(n_colors, max_depth);
        const std::vector<int64_t>& shape = mask.shape;
        const int ndim = mask.ndim();
        const int64_t total = mask.size();
        validate_neighborhood_ndim(ndim);
        if (ndim < 2) throw std::invalid_argument("label expects a label image with ndim >= 2");
        if (conn < 1 || conn > ndim) throw std::invalid_argument("label: conn must be in [1, ndim]");
        if (p != 1 && p != 2) throw std::invalid_argument("label: p must be 1 or 2");
        if (opt.de_table) validate_palette(opt.de_table, n_colors);
        const SliceLayout layout(shape, opt.expand_axes.resolve(ndim, "expand_axes", "expand_exclude_axes"));

        PreparedRaster snapshot;
        int n_used = 0;
        StageClock stage(opt.capture_stages, last_stages_);
        bool early_exit_empty = false;
        {
            std::lock_guard<std::mutex> engine_lock(pool_->mu);
            last_stages_.clear();
            fused_soft_pairs_.clear();
            last_n_conflicts_ = 0;
            n_soft_violations_last_ = 0.0;
            lut_.assign(1, 0);
            sources_.clear();
            const bool track = opt.track_labels || opt.previous.given;
            if (track) sources_.assign(1, 0);

            // 0a. Cast input dtype → int32 (in expand_bufs_.lbl()) AND
            // capture the bg pattern (input == 0) into bg_mask_, all in
            // one parallel pass. For int32 input the cast is still a
            // straight copy (with bg-mask write); the alternative
            // pattern of "skip the copy when input is int32" was a tiny
            // saving but cost us the multi-dtype generality.
            //
            // Tried fusing the min/max reduce from format_labels into
            // this pass - regressed. The data is still cache-hot when
            // format does its own reduce, so no memory traffic is saved,
            // and the per-element compares slow this kernel down.
            expand_bufs_.resize(total);
            bg_mask_.resize(static_cast<size_t>(total));
            int32_t* expanded = expand_bufs_.lbl();
            uint8_t* bg = bg_mask_.data();
            // The runs of labels are listed on the way, while the pixels are at
            // hand, and the next steps work on that list.
            LabelRuns runs(expanded, shape, pool_->pool, n_threads_);
            std::atomic<bool> all_fit{true};
            dispatch_dtype("label", mask.dtype, [&](auto* tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                const T* in = mask.as<T>();
                runs.find([&](int64_t begin, int64_t end) {
                    if (!cast_with_bg<T>(in + begin, expanded + begin, bg + begin, end - begin, pool_->pool, 1))
                        all_fit.store(false, std::memory_order_relaxed);
                });
            });
            fits = all_fit.load();
            if (!fits) return 0;   // the caller compacts and retries
            if (!format_input && runs.low() < 0) throw std::invalid_argument(
                "format_input=False requires nonnegative labels");
            stage("cast");

            // 0b. Compact nonzero labels to 1..N. When format_input=False the
            // caller is asserting labels are already 1..N.
            const int32_t* expand_input = expanded;
            int32_t input_max_label = runs.high();
            if (!format_input) check_table_size(input_max_label, total, "format_input=False requires labels 1..N");
            else if (runs.low() >= 0) input_max_label = runs.compact(first_seen);
            else {
                // The lowest label is the background.
                if (first_seen) format_labels_inplace_first_seen(expanded, total, pool_->pool, n_threads_);
                else format_labels_inplace(expanded, total, pool_->pool, n_threads_);
                runs.find([&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) bg[i] = expanded[i] == 0;
                });
                input_max_label = runs.high();
            }
            // Empty / all-bg input: output is all zeros, no expansion /
            // coloring needed.
            if (format_input && input_max_label == 0) {
                if (!prepared && out_ptr) std::memset(out_ptr, 0, static_cast<size_t>(total) * sizeof(uint8_t));
                early_exit_empty = true;
            }
            // 0c. Separate pieces of a label become cells of their own.
            if (opt.split && (out_ptr || prepared) && !track
                && !opt.extra_edges.given && !opt.soft_extra_edges.given)
                input_max_label = runs.split(input_max_label, wrap);
            runs.write();
            stage("format");
        if (!early_exit_empty) {

            if (track) {
                sources_ = label_values(source, expand_input, input_max_label);
                stage("track");
            }

            // 1. Expand labels (Voronoi). With ``expand=False`` we skip
            // this step entirely and let find_pairs / build_csr / color
            // operate directly on the (possibly bg-heavy) cast+formatted
            // buffer. find_pairs already skips lbl==0 cells, and the bg
            // pattern is preserved through to apply_lut via bg_mask_, so
            // the only difference is that the colored output retains the
            // original bg pattern instead of the Voronoi-expanded one.
            //
            // When expand=True the ND driver dispatches on p at compile
            // time: p=1 → Saito-Toriwaki sweep; p=2 → Felzenszwalb
            // envelope. Result lands in expand_bufs_.lbl().
            // Resolve expand strategy. Default is "clean": ND Lp Voronoi
            // expand fused with an antipodal-bridge test and a despur
            // peel-back cascade in one pass (subsumes despur, so
            // despur_iters is unused on that path).
            // When `clean_mask=false` (default) and the "clean" expand
            // mode is in use, the output LUT should be applied to the
            // ORIGINAL foreground labels (before the clean pass zeroes
            // bridge/stub pixels as graph barriers). The picker's
            // coloring is still built from the cleaned graph; we only
            // redirect the final pixel-by-pixel LUT lookup. Snapshot the
            // post-format / pre-expand labels here so apply_color_lut_
            // can use them.
            const bool need_orig_snapshot = !clean_mask && clean;
            if (need_orig_snapshot) {
                orig_labels_.assign(expand_input, expand_input + total);
            }
            // Labels are still propagated exactly. Only the final distance
            // transpose is optional once no later stage consumes distances.
            const bool keep_distances = weight_objective != 0 && weight_mode != 4;
            std::vector<int64_t> graph_shape = shape;
            const int active_axes = static_cast<int>(std::count_if(shape.begin(), shape.end(),
                [](int64_t extent) { return extent > 1; }));
            // Retaining the final layout saves a full label transpose for
            // large 2D fields. Thin higher-dimensional cleanup loses locality
            // in this layout; order-sensitive floating reducers keep their path.
            bool exact_weight_order = weight_mode <= 4;
            if (weight_objective != 0 && weight_mode == 3) {
                // Integer distance sums are order-independent while every
                // possible partial sum remains exactly representable.
                long double max_distance = 0;
                for (int64_t extent : shape)
                    max_distance += static_cast<long double>(extent - 1) * (extent - 1);
                const int64_t neighbors = detail::count_forward_neighbors(
                    shape, conn, connect_radius);
                exact_weight_order = 2 * max_distance * total * neighbors <= (uint64_t{1} << 53);
            }
            const bool retained = retain_layout && expand && !layout.first_axis && p == 2 && active_axes == 2
                && total >= 262144 && !clean_mask && despur_iters == 0 && (weight_objective == 0 || exact_weight_order)
                && std::all_of(shape.begin(), shape.end(), [](int64_t extent) {
                    return extent == 1 || extent >= 128;
                }) && !l2_needs_wide_distance(shape);

            if (expand) {
                expand_slices(expand_input, nullptr, expand_bufs_, layout, pool_->pool, n_threads_,
                              p, clean, wrap, keep_distances, retained ? &graph_shape : nullptr);
                expanded = expand_bufs_.lbl();
            }
            // (Suppress unused-var warning when expand=false - expanded
            // already equals expand_input == expand_bufs_.lbl().)
            (void)expand_input;
            if (retained) {
                expanded = expand_bufs_.lbl_T();
                // Expansion removes singleton axes. Preserve the effective
                // neighborhood when callers requested connectivity by rank.
                conn = std::min(conn, static_cast<int>(graph_shape.size()));
                soft_conn = std::min(soft_conn, static_cast<int>(graph_shape.size()));
            }
            stage("expand");

            // 1b. Optional label-aware despur. After expand_labels
            // fills the gaps between adjacent cells, two cells that
            // originally touched only at a single point may now share
            // a 1-pixel-wide "convergence pixel" - one cell narrows
            // to a single-same-label-neighbor pixel inside another's
            // territory. These convergence points create K_5
            // obstructions in densely-packed segmentations (5 cells
            // meeting at a corner) that prevent 4-coloring at conn=1
            // r=1. Iterative despur strips them: pixels with ≤
            // threshold same-label face-neighbors become bg. Iter 1
            // is empirically enough to break the K_5 cascade and
            // reach n=4 on dense microscopy data; iter 2 (default) is
            // chosen with margin. Running to convergence is NOT
            // monotonically better - on dense data past ~iter 20 the
            // cascade can eliminate small cells, allowing previously-
            // buffered cells to touch and form a new K_5 that pushes
            // n_used back up to 5. Stay well below that cliff.
            //
            // ``despur_remove_thin`` ALSO catches 1-voxel-thick straight
            // interior pixels (the 1462 thin bridges L1 Voronoi creates
            // on MM-class data). Off by default in the labeling pipeline
            // because removing those edges triggers the same picker
            // heuristic failure as the iter-30 cliff, just earlier (at
            // iter 2 instead of iter 30). The principled fix is the
            // default ``expand_mode="clean"``, which never creates
            // the thin bridges in the first place.
            // ``lut_lbl_ptr`` is the buffer apply_color_lut_ reads at the
            // end: by default that's the post-expand ``expanded`` buffer.
            // When despur runs we want to keep coloring the spur pixels
            // with their parent cell's color rather than turning them
            // into bg, so we save the pre-despur labels into ``lut_lbl_``
            // and use that for the final LUT application. Despur still
            // modifies ``expanded`` in place so find_pairs / coloring
            // operate on the despurred graph.
            // Original foreground seeds retain their own label before the
            // final sweep. Clean output uses the pre-expansion snapshot.
            const int32_t* lut_lbl_ptr = retained ? expand_bufs_.lbl() : expanded;
            if (despur_iters > 0 && expand) {
                lut_lbl_.assign(expanded, expanded + total);
                lut_lbl_ptr = lut_lbl_.data();
                // Spurs are judged within the slices that grew.
                expand_bufs_.gather_slices(layout, pool_->pool, n_threads_);
                const std::vector<int64_t> slice_shape = layout.slice_shape();
                const int64_t slices = layout.slices(), slice_size = slices ? total / slices : 0;
                if (!despur_remove_thin) despur_face_count_.assign((size_t)slice_size, 0);
                for (int64_t s = 0; s < slices; ++s) {
                    int32_t* slice = expand_bufs_.lbl() + s * slice_size;
                    if (despur_remove_thin) {
                        delete_spurs_labels_nd_inplace<int32_t>(
                            slice, slice_shape, /*threshold=*/1,
                            despur_iters, &pool_->pool, n_threads_,
                            despur_remove_thin);
                    } else {
                        compute_face_count_nd<int32_t>(
                            slice, despur_face_count_.data(), slice_shape,
                            &pool_->pool, n_threads_);
                        despur_via_face_count_nd<int32_t>(
                            slice, despur_face_count_.data(), slice_shape,
                            /*threshold=*/1, &pool_->pool, n_threads_, despur_iters);
                    }
                }
                expand_bufs_.scatter_slices(layout, pool_->pool, n_threads_, /*distances=*/false);
                expanded = expand_bufs_.lbl();
                stage("despur");
            }

            // 2. Find adjacency pairs. Parallel max-reduce first
            // (was a single-threaded 1.2 ms loop at 2048²).
            const int32_t max_label = parallel_max_label_(expanded, total);
            const int32_t n_labels = distinct_labels_(expanded, total, max_label);
            stage("max_scan");
            const int wobj = weight_objective;
            const int wmode = weight_mode;
            std::vector<std::pair<int32_t, int32_t>> pairs;
            std::vector<double> pair_primary;
            std::vector<int32_t> pair_counts;
            if (wobj != 0) {
                // Fused weighted find_pairs: same parallel scan computes
                // a per-pair reducer over (d_i + d_j) at boundary pixels.
                // The reducer (min/max/mean/count/harmonic) is picked by
                // weight_mode; templated dispatch eliminates dead branches.
                auto scan_weighted = [&](auto* distances) {
                    switch (static_cast<ReduceMode>(wmode)) {
                        case ReduceMode::Max:
                            pairs = find_pairs_weighted_<ReduceMode::Max>(
                                expanded, distances, graph_shape, conn, wrap,
                                n_labels, pair_primary, pair_counts, connect_radius); break;
                        case ReduceMode::Mean:
                            pairs = find_pairs_weighted_<ReduceMode::Mean>(
                                expanded, distances, graph_shape, conn, wrap,
                                n_labels, pair_primary, pair_counts, connect_radius); break;
                        case ReduceMode::Count:
                            pairs = find_pairs_weighted_<ReduceMode::Count>(
                                expanded, distances, graph_shape, conn, wrap,
                                n_labels, pair_primary, pair_counts, connect_radius); break;
                        case ReduceMode::Harmonic:
                            pairs = find_pairs_weighted_<ReduceMode::Harmonic>(
                                expanded, distances, graph_shape, conn, wrap,
                                n_labels, pair_primary, pair_counts, connect_radius); break;
                        case ReduceMode::MeanInv:
                            pairs = find_pairs_weighted_<ReduceMode::MeanInv>(
                                expanded, distances, graph_shape, conn, wrap,
                                n_labels, pair_primary, pair_counts, connect_radius); break;
                        case ReduceMode::Min:
                        default:
                            pairs = find_pairs_weighted_<ReduceMode::Min>(
                                expanded, distances, graph_shape, conn, wrap,
                                n_labels, pair_primary, pair_counts, connect_radius); break;
                    }
                };
                // No expansion means zero boundary costs; never read scratch
                // left behind by a previous call on the shared engine.
                if (expand && expand_bufs_.wide_distance())
                    scan_weighted(expand_bufs_.dist64());
                else
                    scan_weighted(expand ? (retained ? expand_bufs_.dist_T() : expand_bufs_.dist()) : nullptr);
                pair_primary.resize(pairs.size(), 0.0);
                if (min_contact > 1) {
                    size_t kept = 0;
                    for (size_t i = 0; i < pairs.size(); ++i) {
                        if (pair_counts[i] < min_contact) continue;
                        pairs[kept] = pairs[i];
                        pair_primary[kept] = pair_primary[i];
                        pair_counts[kept++] = pair_counts[i];
                    }
                    pairs.resize(kept);
                    pair_primary.resize(kept);
                    pair_counts.resize(kept);
                }
            } else if (min_contact > 1) {
                // Contact-filtered pair-find: tracks per-pair pixel-
                // contact count via ReduceMode::Count and drops pairs
                // whose count is below `min_contact`. At r=2 the
                // wider neighbor window picks up cells that share
                // only a 1-pixel "leak" through a bg gap (median
                // r=2-only contact is 2 on mm-class data, vs 44 for
                // legitimate r=1 face-adjacent pairs). Filtering
                // these by contact count removes the spurious
                // Mycielski-like obstruction that pushes χ from 4 to
                // 5. Applied at every radius when explicitly requested.
                std::vector<double> primary_unused;
                pair_counts.clear();
                pairs = find_pairs_weighted_<ReduceMode::Count>(
                    expanded, static_cast<const int32_t*>(nullptr), graph_shape, conn, wrap,
                    n_labels, primary_unused, pair_counts,
                    connect_radius);
                // Filter pairs by count.
                int kept = 0;
                for (size_t i = 0; i < pairs.size(); ++i) {
                    if (pair_counts[i] >= min_contact) {
                        pairs[kept] = pairs[i];
                        ++kept;
                    }
                }
                pairs.resize(kept);
            } else if (soft_conn > 0 && soft_radius > 0 &&
                        soft_conn >= conn &&
                        soft_radius >= connect_radius &&
                        (soft_conn > conn || soft_radius > connect_radius) &&
                        max_label > 0) {
                // Fused base+soft pair-find: one pixel walk emits both
                // base pairs (at conn, connect_radius) and the delta
                // pairs at (soft_conn, soft_radius) excluding base.
                // Replaces the separate post-pass scan for the soft
                // auto-builder; saves the second pixel walk + HT init +
                // merge on the soft side. Falls through to the single-
                // emit path when no soft kernel is requested or when it
                // would be a subset of the base.
                const int64_t n_fwd_base = detail::
                    count_forward_neighbors(graph_shape, conn, connect_radius);
                const int64_t n_fwd_soft = detail::
                    count_forward_neighbors(graph_shape, soft_conn, soft_radius);
                const int64_t n_fwd_delta = std::max<int64_t>(1, n_fwd_soft - n_fwd_base);
                // The sizes are hints: each thread starts at its share and
                // its tables grow as they fill (see GrowTable in
                // connect.hpp). Count only axes longer than one, so a
                // retained layout that drops unit axes starts from the same
                // sizes, and so orders the pairs, exactly as the original
                // layout does.
                int graph_ndim = 0;
                for (int64_t extent : graph_shape) graph_ndim += extent > 1;
                find_pairs_dual_nd_unpadded<int32_t>(
                    expanded, graph_shape, conn, connect_radius,
                    soft_conn, soft_radius,
                    initial_ht_size_(graph_ndim, n_fwd_base, n_labels),
                    initial_ht_size_(graph_ndim, n_fwd_delta, n_labels),
                    n_threads_, pool_->pool, wrap,
                    pairs, fused_soft_pairs_, &fp_dual_ht_bufs_);
            } else if (soft_conn > 0 && soft_radius > 0 &&
                       (soft_conn > conn || soft_radius > connect_radius) &&
                       max_label > 0) {
                // The hard and soft kernels are incomparable: one has the
                // richer connectivity while the other has the larger radius.
                // The dual builder enumerates a containing soft kernel, so it
                // cannot represent this union. Scan each kernel independently
                // and remove hard pairs from the soft preference set.
                pairs = find_pairs_(expanded, graph_shape, conn, wrap,
                                    max_label, connect_radius);
                auto soft_all = find_pairs_(expanded, graph_shape, soft_conn, wrap,
                                            max_label, soft_radius);
                fused_soft_pairs_.clear();
                std::set_difference(
                    soft_all.begin(), soft_all.end(),
                    pairs.begin(), pairs.end(),
                    std::back_inserter(fused_soft_pairs_));
            } else {
                // Unified pair-find: `connect_radius` widens the
                // neighbor offset window (Chebyshev distance) for
                // each pixel. radius=1 is the standard 8-connectivity
                // path; radius>1 catches near-adjacent cells
                // separated by a thin gap of another cell's
                // territory. Same parallel + offset-precomputed
                // kernel regardless of radius.
                pairs = find_pairs_(expanded, graph_shape, conn, wrap,
                                     max_label, connect_radius);
                fused_soft_pairs_.clear();
            }
            // Canonical sort: orders pairs by (src, dst). Without this,
            // pairs come from HT iteration (slot order = hash-mixed,
            // dependent on offset enumeration order). Same EDGE SET
            // produces different CSR neighbor-iteration order, which
            // TabuCol's heuristic can be sensitive to. Sorting gives
            // determinism + matches the legacy weight-find_pairs path
            // that emitted in canonical order via sort+unique.
            if (wobj == 0) {
                sort_pairs(pairs);
            } else {
                // Keep measurements aligned while canonicalizing edge order.
                std::vector<size_t> order(pairs.size());
                std::iota(order.begin(), order.end(), size_t{0});
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return pairs[a] < pairs[b];
                });
                auto old_pairs = pairs;
                auto old_primary = pair_primary;
                auto old_counts = pair_counts;
                for (size_t i = 0; i < order.size(); ++i) {
                    pairs[i] = old_pairs[order[i]];
                    pair_primary[i] = old_primary[order[i]];
                    pair_counts[i] = old_counts[order[i]];
                }
            }
            if ((wobj != 0 || min_contact > 1) &&
                soft_conn > 0 && soft_radius > 0 &&
                (min_contact > 1 || soft_conn > conn || soft_radius > connect_radius)) {
                auto soft_all = find_pairs_(expanded, graph_shape, soft_conn, wrap,
                                            max_label, soft_radius);
                std::set_difference(soft_all.begin(), soft_all.end(),
                                    pairs.begin(), pairs.end(),
                                    std::back_inserter(fused_soft_pairs_));
            }
            stage("find_pairs");
            static bool dbg_pairs = std::getenv("NCOLOR_DEBUG_PAIRS") != nullptr;
            if (dbg_pairs) {
                std::fprintf(stderr, "[ncolor] find_pairs: %zu pairs "
                              "(conn=%d, radius=%d, ndim=%d)\n",
                              pairs.size(), conn, connect_radius,
                              (int)graph_shape.size());
            }

            // 3. Build CSR (labels are 1..max_label after expand → node = label-1).
            // A cleaned-away cell remains a graph vertex whenever its
            // original pixels will be restored. Otherwise LUT lookup can
            // read past the end and return stale colors from an earlier call.
            const bool restore_cells = need_orig_snapshot || (despur_iters > 0 && expand);
            const int32_t N = restore_cells ? std::max(max_label, input_max_label) : max_label;
            int32_t M = static_cast<int32_t>(pairs.size());

            // Splice the extra edges after the connect() pairs.
            src_idx_.resize(static_cast<size_t>(M) + n_extra);
            dst_idx_.resize(static_cast<size_t>(M) + n_extra);
            for (int32_t i = 0; i < M; ++i) {
                src_idx_[i] = pairs[i].first - 1;
                dst_idx_[i] = pairs[i].second - 1;
            }
            for (int32_t e = 0; e < n_extra; ++e) {
                int32_t a = extra_ptr[2 * e];
                int32_t b = extra_ptr[2 * e + 1];
                if (a < 1 || b < 1 || a > N || b > N || a == b) {
                    // Skip invalid entries.
                    continue;
                }
                src_idx_[M] = a - 1;
                dst_idx_[M] = b - 1;
                ++M;
            }
            src_idx_.resize(M);
            dst_idx_.resize(M);
            // Boundary-weighted opt-in path: convert per-pair reducer
            // values (collected during find_pairs) to weights per
            // ``weight_mode`` and build a CSR with parallel weights[].
            //   Min/Max:  w = 1 / (1 + primary)             (inverse-distance)
            //   Mean:     w = 1 / (1 + primary / counts)    (inverse-mean)
            //   Count:    w = counts                        (boundary length)
            //   Harmonic: w = primary                       (Σ 1/(1+d))
            std::vector<double> pair_w;
            const double* edge_weights_ptr = nullptr;
            if (wobj != 0 && M > 0) {
                pair_w.resize(static_cast<size_t>(M));
                const auto mode = static_cast<ReduceMode>(wmode);
                for (int32_t i = 0; i < M; ++i) {
                    // Explicit constraints have no measured boundary. Give
                    // them unit weight, independent of the reducer mode.
                    if (static_cast<size_t>(i) >= pairs.size()) {
                        pair_w[i] = 1.0;
                        continue;
                    }
                    if (mode == ReduceMode::Mean) {
                        const double mean = pair_counts[i] > 0
                            ? pair_primary[i] / static_cast<double>(pair_counts[i])
                            : 0.0;
                        pair_w[i] = 1.0 / (1.0 + mean);
                    } else if (mode == ReduceMode::Count) {
                        pair_w[i] = static_cast<double>(pair_counts[i]);
                    } else if (mode == ReduceMode::Harmonic) {
                        pair_w[i] = pair_primary[i];
                    } else if (mode == ReduceMode::MeanInv) {
                        // Length-normalized harmonic: mean of 1/(1+d) over
                        // boundary pixels. Removes the "long-boundary bias"
                        // of plain Harmonic, so peripheral cells with much
                        // Voronoi-extended boundary aren't penalized.
                        pair_w[i] = pair_counts[i] > 0
                            ? pair_primary[i] / static_cast<double>(pair_counts[i])
                            : 0.0;
                    } else {  // Min or Max
                        pair_w[i] = 1.0 / (1.0 + pair_primary[i]);
                    }
                }
                build_csr_from_pairs_weighted(
                    src_idx_.data(), dst_idx_.data(), pair_w.data(),
                    N, M, indptr_, indices_, edge_weights_);
                edge_weights_ptr = edge_weights_.data();
            } else {
                build_csr_from_pairs(src_idx_.data(), dst_idx_.data(),
                                                 N, M, indptr_, indices_);
            }
            stage("build_csr");

            // The caller's palette, or the viridis default.
            std::vector<double> de_table_vec;
            const double* de_ptr = nullptr;
            if (wobj != 0) {
                if (opt.de_table != nullptr) {
                    const size_t total_de = static_cast<size_t>(n_colors + 1) * (n_colors + 1);
                    de_table_vec.assign(opt.de_table, opt.de_table + total_de);
                    de_ptr = de_table_vec.data();
                }
                if (de_ptr == nullptr) {
                    de_table_vec = default_palette(n_colors);
                    de_ptr = de_table_vec.data();
                }
            }

            // 4. Coloring; see picker.hpp.
            const bool kept = !prepared && opt.previous.given &&
                keep_colors_(N, n_colors, opt.previous);
            n_used = prepared ? (N > 0 ? 1 : 0) : kept ? palette_size_(N) : solve_coloring_(N, n_colors, max_depth, rand_period,
                                     color_mode, edge_weights_ptr, de_ptr, wobj);
            stage("color");

            // 4b. Optional soft-edge local search. Operates on the valid
            // hard coloring just found, recoloring vertices (without
            // breaking hard adjacency) to reduce the count of soft edges
            // whose endpoints share a color. See cpp/soft_color.hpp.
            n_soft_violations_last_ = 0.0;
            // Soft edges can come from either an explicit (E, 2) array
            // (soft_ptr/n_soft) OR from auto-build using
            // a richer (soft_conn, soft_radius) kernel. The latter is
            // cheaper since it stays in C++ and reuses find_pairs.
            std::vector<int32_t> auto_soft_pairs_flat;
            int32_t n_soft_eff = n_soft;
            const int32_t* soft_ptr_eff = soft_ptr;
            if (n_soft == 0 && soft_conn > 0 && soft_radius > 0
                && N > 0 && n_used > 0) {
                // Delta pairs were already computed in the fused base+soft
                // find_pairs call (stage 2). Re-pack them as a flat int32
                // array for build_soft_csr. The fused-scan path is empty
                // when (soft_conn ≤ conn AND soft_radius ≤ connect_radius);
                // we get an empty list and the soft search no-ops cleanly.
                auto_soft_pairs_flat.reserve(2 * fused_soft_pairs_.size());
                for (auto& p : fused_soft_pairs_) {
                    auto_soft_pairs_flat.push_back(p.first);
                    auto_soft_pairs_flat.push_back(p.second);
                }
                n_soft_eff = static_cast<int32_t>(
                    auto_soft_pairs_flat.size() / 2);
                soft_ptr_eff = auto_soft_pairs_flat.data();
            }
            if (n_soft_eff > 0 && N > 0 && n_used > 0) {
                build_soft_csr(
                    N, n_soft_eff, soft_ptr_eff, /*weights_in=*/nullptr,
                    soft_indptr_, soft_indices_, soft_weights_);
                stage("soft_csr");
                // Triangle-count weights bias the search toward fixing
                // edges inside dense soft sub-cliques (K_4-soft clusters
                // like the logo cluster) ahead of isolated leak/noise
                // edges. Replaces uniform weights. See compute_triangle
                // _weights for the rationale. Cost: O(sum of soft-deg²)
                // ≈ tiny on our test images (avg soft-deg < 1).
                compute_triangle_weights(
                    N, soft_indptr_.data(), soft_indices_.data(),
                    soft_weights_);
                stage("soft_weights");
                if (!prepared) n_soft_violations_last_ = settle_soft_(N, n_used, n_colors, kept, wobj != 0);
                stage("soft_search");
                // The soft search may have vacated a color; keep the
                // reported count and the pixel values in step. Kept colors
                // hold still, even when one falls out of use.
                if (!prepared) n_used = kept ? palette_size_(N) : densify_colors(colors_, N);
            }

            // 5. Build LUT (expanded[i] is in 1..N, so lut size = N+1) and
            // apply it to the fg-label buffer. Default (clean_mask=false)
            // uses the pre-expand snapshot ``orig_labels_`` so original-fg
            // pixels keep their cell's color even if the clean expand zeroed
            // them as barriers for graph cleanup. With clean_mask=true,
            // the post-expand buffer (lut_lbl_ptr) is used and the clean expand
            // barriers surface as 0 in the output.
            const int32_t* lut_src =
                (need_orig_snapshot ? orig_labels_.data() : lut_lbl_ptr);
            if (prepared) {
                snapshot.n_vertices = N;
                snapshot.indptr = indptr_;
                snapshot.indices = indices_;
                snapshot.src = src_idx_;
                snapshot.dst = dst_idx_;
                if (wobj != 0 && M > 0) snapshot.edge_weights = edge_weights_;
                if (n_soft_eff > 0 && N > 0) {
                    snapshot.soft_indptr = soft_indptr_;
                    snapshot.soft_indices = soft_indices_;
                    snapshot.soft_weights = soft_weights_;
                }
                size_t foreground = 0;
                if (total >= 262144 && N > 0) {
                    // Check the limit between blocks so the inner reduction
                    // can vectorize. Small snapshots always use dense storage.
                    constexpr int64_t block = 4096;
                    for (int64_t begin = 0; begin < total; begin += block) {
                        const int64_t end = std::min(total, begin + block);
                        for (int64_t i = begin; i < end; ++i)
                            foreground += (bg_mask_[i] == 0) & (lut_src[i] != 0);
                        if (foreground > static_cast<size_t>(total) / 32) break;
                    }
                }
                snapshot.sparse_render = N == 0 || (total >= 262144 && foreground <= static_cast<size_t>(total) / 32);
                snapshot.allocate_render(snapshot.sparse_render ? foreground : static_cast<size_t>(total), N);
                if (snapshot.sparse_render) snapshot.render_positions.reserve(foreground);
                std::visit([&](auto& render_labels) {
                    using Label = typename std::decay_t<decltype(render_labels)>::value_type;
                    if (snapshot.sparse_render) {
                        size_t j = 0, begin = 0;
                        while (begin < static_cast<size_t>(total)) {
                            // The byte mask uses zero for foreground. Let the
                            // platform's byte search skip long background runs.
                            const auto* hit = static_cast<const uint8_t*>(std::memchr(
                                bg_mask_.data() + begin, 0, static_cast<size_t>(total) - begin));
                            if (!hit) break;
                            const size_t i = static_cast<size_t>(hit - bg_mask_.data());
                            if (lut_src[i]) {
                                snapshot.render_positions.push_back(i);
                                render_labels[j++] = static_cast<Label>(lut_src[i]);
                            }
                            begin = i + 1;
                        }
                    } else {
                        dispatch_parallel(pool_->pool, static_cast<size_t>(total),
                            static_cast<size_t>(n_threads_) * DISPATCH_CHUNKS_PER_THREAD,
                            [&](size_t begin, size_t end) {
                                for (size_t i = begin; i < end; ++i)
                                    render_labels[i] = bg_mask_[i] ? 0 : static_cast<Label>(lut_src[i]);
                            });
                    }
                }, snapshot.render_labels);
            } else {
                lut_.assign(static_cast<size_t>(N) + 1, 0);
                for (int32_t i = 0; i < N; ++i) lut_[i + 1] = colors_[i];
                if (out_ptr) apply_color_lut_(lut_src, out_ptr, total);
            }
            stage("apply_lut");
        }  // close: if (!early_exit_empty)
        if (prepared) {
            snapshot.shape = shape;
            snapshot.wrap = wrap;
            snapshot.weight_objective = weight_objective;
            if (early_exit_empty) {
                snapshot.sparse_render = true;
                snapshot.allocate_render(0, 0);
            }
            snapshot.ready = true;
            *prepared = std::move(snapshot);
        }
        }  // engine lock
        return n_used;
    }

    template <typename T>
    T locked_(const T& member) const {
        std::lock_guard<std::mutex> lock(pool_->mu);
        return member;
    }

    // Parallel max-reduce over the (already-expanded) int32 label buffer.
    // Below the threshold runs serially (dispatch overhead exceeds work).
    // How many distinct nonzero labels an image holds, for sizing the
    // adjacency hashtables. They were sized from the largest label
    // value, which is the same thing for compacted labels and wildly
    // different for sparse ids: an image whose 500 cells were numbered
    // up to a million got a table for a million, 9.4 ms of connect()
    // against 0.6 ms for the same cells numbered 1..500. Distinct count
    // is what the table actually has to hold. Dense ranges use atomic
    // presence flags; sparse ranges use sorted unique values so scratch
    // scales with pixels rather than the largest source identifier.
    int32_t distinct_labels_(const int32_t* lbl, int64_t total,
                             int32_t max_label) {
        // Only when the table it can shrink is big. Below this the
        // table sized from max_label is small enough that allocating
        // and probing it costs less than counting, and the count is
        // not free: every thread scatters byte stores into one array
        // that, for compacted labels, is a few hundred bytes, so the
        // threads fight over the same cache lines. Measured with the
        // pass unconditional: connect() 0.74x across the corpus and
        // 0.10x on a 64-core machine, for inputs the pass could not
        // have helped. Above the threshold the array is large, the
        // stores spread out, and the pass pays for itself many times.
        if (max_label > 0 && max_label <= DISTINCT_PASS_MIN_MAX_LABEL) return max_label;
        if (max_label <= 0 || max_label > std::max<int64_t>(65536, total * 4)) {
            std::vector<int32_t> values;
            if (max_label > 0) values.reserve(static_cast<size_t>(total));
            for (int64_t i = 0; i < total; ++i)
                if (lbl[i] != 0) values.push_back(lbl[i]);
            std::sort(values.begin(), values.end());
            return static_cast<int32_t>(std::unique(values.begin(), values.end()) - values.begin());
        }
        const size_t required = static_cast<size_t>(max_label) + 1;
        if (seen_.size() < required) {
            std::vector<std::atomic<uint8_t>> fresh(required);
            seen_.swap(fresh);
        }
        for (size_t i = 0; i < required; ++i) std::atomic_init(&seen_[i], uint8_t{0});
        auto mark = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                const int32_t v = lbl[i];
                if (v > 0 && !seen_[v].load(std::memory_order_relaxed))
                    seen_[v].store(1, std::memory_order_relaxed);
            }
        };
        if (n_threads_ <= 1 || total < 8192) mark(0, total);
        else dispatch_parallel(pool_->pool, static_cast<size_t>(total),
            static_cast<size_t>(n_threads_) * DISPATCH_CHUNKS_PER_THREAD, mark);
        int64_t n = 0;
        for (size_t v = 1; v < required; ++v)
            n += seen_[v].load(std::memory_order_relaxed);
        return static_cast<int32_t>(n);
    }

    int32_t parallel_max_label_(const int32_t* lbl, int64_t total) {
        int32_t max_label = 0;
        if (n_threads_ <= 1 || total < 8192) {
            for (int64_t i = 0; i < total; ++i) {
                if (lbl[i] > max_label) max_label = lbl[i];
            }
            return max_label;
        }
        const size_t total_sz = static_cast<size_t>(total);
        const size_t n_chunks = static_cast<size_t>(n_threads_) *
                                DISPATCH_CHUNKS_PER_THREAD;
        const size_t actual_chunks = std::min(n_chunks, total_sz);
        const size_t chunk_sz = (total_sz + actual_chunks - 1) / actual_chunks;
        partials_.assign(actual_chunks, 0);
        std::atomic<size_t> next{0};
        int32_t* partials_ptr = partials_.data();
        pool_->pool.parallel([&, partials_ptr]() {
            size_t idx;
            while ((idx = next.fetch_add(1, std::memory_order_relaxed)) < actual_chunks) {
                const size_t i0 = idx * chunk_sz;
                const size_t i1 = std::min(i0 + chunk_sz, total_sz);
                int32_t m = 0;
                for (size_t i = i0; i < i1; ++i) if (lbl[i] > m) m = lbl[i];
                partials_ptr[idx] = m;
            }
        });
        for (size_t i = 0; i < actual_chunks; ++i) {
            if (partials_[i] > max_label) max_label = partials_[i];
        }
        return max_label;
    }

    // Adjacent pairs of an int32 label image, sorted: the fused scan with
    // nothing beyond the hard kernel. Returns {} when max_label is 0.
    std::vector<std::pair<int32_t, int32_t>> find_pairs_(
            const int32_t* labels, const std::vector<int64_t>& shape,
            int conn, bool wrap, int32_t max_label, int radius = 1) {
        std::vector<std::pair<int32_t, int32_t>> pairs, none;
        if (max_label == 0) return pairs;
        const int64_t n_fwd = detail::count_forward_neighbors(shape, conn, radius);
        const uint64_t hint = initial_ht_size_(static_cast<int>(shape.size()), n_fwd, max_label);
        find_pairs_dual_nd_unpadded<int32_t>(
            labels, shape, conn, radius, conn, radius, hint, /*soft_hint=*/1,
            n_threads_, pool_->pool, wrap, pairs, none, &fp_dual_ht_bufs_);
        sort_pairs(pairs);
        return pairs;
    }

    // Seed hashtable size for find_pairs. 2*n_fwd*max_label is correct for
    // planar (2D) adjacency graphs (avg degree < 6 ⇒ 2*n_fwd=4 has
    // headroom), but undersizes non-planar ND graphs. Give ndim≥3 enough
    // headroom (degree ~32) to size correctly on the first try; the
    // retry-on-full loop guarantees correctness if even this is low.
    static uint64_t initial_ht_size_(int ndim, int64_t n_fwd,
                                     int32_t n_labels) {
        int64_t deg = 2 * std::min<int64_t>(n_fwd, HT_SIZE_CAP / 2);
        if (ndim >= 3) deg = std::max<int64_t>(deg, 32);
        const int64_t ht_raw = std::min<int64_t>(HT_SIZE_CAP,
            deg * static_cast<int64_t>(n_labels));
        return static_cast<uint64_t>(
            ipow2_ge(std::max<int64_t>(ht_raw, MIN_HT_SIZE)));
    }
    // Absolute safety cap on table growth (2^31 slots). Never reached for
    // realistic inputs - distinct edges ≤ max_label² forces termination
    // far sooner - but bounds the retry loop against a pathological case.
    static constexpr uint64_t HT_SIZE_CAP = (uint64_t{1} << 31);

    // Weighted variant: same parallel scan also computes a per-pair
    // reducer over the boundary using the EDT distance map. ``Mode``
    // picks the reducer (min/max/mean/count/harmonic of d_i+d_j).
    // Out arrays ``primary``/``counts`` are parallel to the returned
    // pair list; the caller picks the right one per mode.
    template <ReduceMode Mode, typename Distance>
    std::vector<std::pair<int32_t, int32_t>> find_pairs_weighted_(
            const int32_t* labels, const Distance* dist,
            const std::vector<int64_t>& shape,
            int conn, bool wrap, int32_t max_label,
            std::vector<double>& primary,
            std::vector<int32_t>& counts,
            int radius = 1) {
        primary.clear(); counts.clear();
        if (max_label == 0) return {};
        const int ndim = static_cast<int>(shape.size());
        const int64_t n_fwd = detail::count_forward_neighbors(
            shape, conn, radius);
        uint64_t ht_size = initial_ht_size_(ndim, n_fwd, max_label);
        // Retry-on-full (see find_pairs_): the weighted reducer arrays are
        // re-cleared and refilled on each call, so a retry is self-consistent.
        for (;;) {
            auto out = find_pairs_weighted_nd_unpadded<int32_t, Mode>(
                labels, dist, shape, conn,
                ht_size, n_threads_, pool_->pool, wrap,
                primary, counts, radius,
                &fp_ht_buf_, &fp_primary_buf_, &fp_counts_buf_);
            if (out.size() < ht_size || ht_size >= HT_SIZE_CAP) return out;
            ht_size <<= 1;
        }
    }

    // pick_() on the Solver's own graph.
    int solve_coloring_(int32_t N, int n_colors,
                        int max_depth, int rand_period,
                        int color_mode,
                        const double* edge_weights = nullptr,
                        const double* de_table = nullptr,
                        int weight_obj = 0) {
        return pick_(N, n_colors, max_depth, rand_period, color_mode, edge_weights, de_table, weight_obj,
                     indptr_, indices_, src_idx_, dst_idx_);
    }

    // Apply the color LUT to ``expanded[i]``: bg pixels (bg_mask_[i]==1)
    // get color 0; foreground pixels get ``lut_[expanded[i]]``. Parallel
    // when total >= 8192. The bg pattern was captured by ``cast_with_bg``
    // at the start of label(); using a uint8 mask here keeps the inner
    // loop typeless wrt the original input dtype.
    // Apply LUT to fg pixels. bg pixels (bg_mask_[i] == 1) ALWAYS get
    // 0 in the output - `expand` is an internal graph-building thing,
    // not a visual fill. ``src`` provides the label for each fg pixel:
    //   - default (clean_mask=false): a pre-clean-expand snapshot of the
    //     fg labels, so original-fg pixels never lose their cell color
    //     to a barrier zero from the clean expand.
    //   - clean_mask=true OR no snapshot available: the post-expand
    //     buffer (lut_lbl_ptr), which surfaces the clean expand's barriers
    //     as 0 in the output too.
    void apply_color_lut_(const int32_t* src, uint8_t* out_ptr,
                           int64_t total) {
        const int nt = std::max(1, n_threads_);
        const uint8_t* bg_p = bg_mask_.data();
        const uint8_t* lp = lut_.data();
        if (nt == 1 || total < 8192) {
            for (int64_t i = 0; i < total; ++i) {
                out_ptr[i] = bg_p[i] ? 0 : lp[src[i]];
            }
            return;
        }
        dispatch_parallel(pool_->pool, static_cast<size_t>(total),
            static_cast<size_t>(nt) * DISPATCH_CHUNKS_PER_THREAD,
            [bg_p, src, lp, out_ptr](size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    out_ptr[i] = bg_p[i] ? 0 : lp[src[i]];
                }
            });
    }

    template <typename V>
    static void drop_(V& v) { V().swap(v); }

    // Largest label value for which the adjacency tables are simply
    // sized from it; see distinct_labels_. 65536 labels at the widest
    // 3D degree is a 2M-slot table, 16 MB, which is where oversizing
    // starts to cost more than a pass over the image.
    static constexpr int32_t DISTINCT_PASS_MIN_MAX_LABEL = 65536;

    int n_threads_;
    std::shared_ptr<PoolSlot> pool_;
    ExpandBuffers expand_bufs_;
    std::vector<uint8_t> bg_mask_;     // captured from cast, used by apply_lut
    std::vector<int32_t> partials_;     // max-reduce partials, reused across calls
    std::vector<std::atomic<uint8_t>> seen_;         // distinct-label scratch, reused across calls
    std::vector<int32_t> src_idx_, dst_idx_;
    std::vector<int32_t> indptr_, indices_;
    // Optional parallel-to-indices_ edge weights used by the boundary-
    // weighted coloring path. Empty/unused for the default coloring.
    // Real-valued to encode EDT-distance-based contact strength.
    std::vector<double> edge_weights_;
    // Soft-edge CSR + weights, populated only when soft_extra_edges is
    // passed to label(). Used by soft_local_search.
    std::vector<int32_t> soft_indptr_, soft_indices_;
    std::vector<float>   soft_weights_;
    double n_soft_violations_last_ = 0.0;  // exposed via accessor
    std::vector<uint8_t> colors_;
    std::vector<uint8_t> lut_;
    std::vector<int64_t> sources_;     // see last_sources()
    // Pre-despur copy of the expanded-label buffer, used by apply_lut so
    // spur pixels (zeroed out of the despurred working buffer) still get
    // their parent cell's color in the final image. Only populated when
    // ``despur_iters > 0``; otherwise apply_lut reads ``expanded`` directly.
    std::vector<int32_t> lut_lbl_;
    // Snapshot of the post-format, pre-expand labels (just the original
    // foreground pixels with their 1..N IDs; bg is 0). Used by
    // apply_color_lut_ when clean_mask=false so original-fg pixels
    // ALWAYS get their cell's color even when the clean expand zeroed them
    // as bridges/stubs for graph cleanup. Only populated when
    // clean_mask=false AND expand_mode="clean" AND expand=true.
    std::vector<int32_t> orig_labels_;
    // Per-pixel same-label face-neighbor count, reused by fast_despur
    // (compute_face_count_nd + despur_via_face_count_nd). Only allocated
    // when fast_despur runs.
    std::vector<uint8_t> despur_face_count_;
    // Persistent per-thread hashtable buffer for find_pairs (n_threads_ *
    // ht_size entries). Reused across calls so we don't pay malloc/free
    // for ~tens of MB on every label() invocation. find_pairs itself
    // re-initializes per-thread slots to HT_EMPTY at the start of each
    // scan, so leaving stale data here between calls is safe.
    std::vector<uint64_t> fp_ht_buf_;
    // Companion scratch for the boundary-weighted find_pairs path only;
    // empty / unused when weight_objective==0 (the default).
    std::vector<double>   fp_primary_buf_;
    std::vector<int32_t>  fp_counts_buf_;
    // Per-thread growable tables (base and soft for each band) for the
    // fused base+soft find_pairs path (auto-build of soft_extra_edges).
    // Empty / unused when soft_conn or soft_radius is 0.
    std::vector<std::vector<uint64_t>> fp_dual_ht_bufs_;
    // Soft (delta-only) pair list captured by the fused base+soft scan in
    // label(). Consumed by the soft_local_search post-pass without a
    // second pixel walk. Cleared on every non-soft label() call.
    std::vector<std::pair<int32_t, int32_t>> fused_soft_pairs_;
    int last_n_conflicts_ = 0;
    std::vector<std::pair<std::string, double>> last_stages_;
    // Per-attempt scratch for the picker's parallel race. Reused across calls.
};

}  // namespace ncolor_cpp

#endif  // NCOLOR_ENGINE_HPP
