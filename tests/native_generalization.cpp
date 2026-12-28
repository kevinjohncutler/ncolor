// Native contracts: allocation, exact wide envelopes, and weighted reducers.
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <set>
#include "expand_lp.hpp"
#include "expand_clean.hpp"
#include "connect.hpp"
#include "delete_spurs.hpp"
#include "delete_spurs_labels.hpp"
#include "fast_despur.hpp"
#include "clique_lb.hpp"
#include "color.hpp"
#include "soft_color.hpp"
#include "blocks.hpp"
#include "format_labels.hpp"
#include "picker.hpp"
#include "cc_label.hpp"

static bool track_allocations = false;
static size_t allocated_bytes = 0;
static size_t tracked_size = 0, full_volume_allocations = 0;
void* operator new(size_t n) {
    if (track_allocations) {
        allocated_bytes += n;
        if (n == tracked_size) ++full_volume_allocations;
    }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
// Standard-library temporary buffers can use nonthrowing allocation.
// Route them through the same allocator so tracking and sanitizers agree.
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); }
    catch (...) { return nullptr; }
}
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

using namespace ncolor_cpp;

static void check_buffers() {
    constexpr int64_t n = 1024 * 1024;
    allocated_bytes = 0;
    ExpandBuffers b;
    track_allocations = true;
    b.resize(n);
    track_allocations = false;
    assert(allocated_bytes == 2 * n * sizeof(int32_t));
    b.lbl_T()[n - 1] = 7;
    b.dist_T()[n - 1] = 9;
    b.use_wide_distance();
    b.dist64()[0] = int64_t{1} << 40;
    assert(b.distance_at(0) == static_cast<double>(int64_t{1} << 40));
    b.resize(3);
    assert(!b.wide_distance());
    b.dist()[0] = 42;
    assert(b.distance_at(0) == 42);
    b.lbl_T()[2] = 1;
    b.resize(n + 13);
    b.lbl_T()[n + 12] = 3;
    b.dist_T()[n + 12] = 4;
    b.release();
    assert(b.size() == 0);
    allocated_bytes = 0;
    track_allocations = true;
    b.resize(n);
    track_allocations = false;
    assert(allocated_bytes == 2 * n * sizeof(int32_t));
    assert(!l2_needs_wide_distance({46341, 2}));
    assert(l2_needs_wide_distance({46342, 2}));
    assert(l2_needs_wide_distance({40000, 40000}));
    bool overflow = false;
    try { l2_needs_wide_distance({INT64_MAX, 2}); }
    catch (const std::overflow_error&) { overflow = true; }
    assert(overflow);
}

static void check_l1_allocations() {
    ForkJoinPool pool(1);
    const std::vector<int64_t> shape{64, 64, 64};
    constexpr size_t n = 64 * 64 * 64;
    std::vector<int32_t> image(n, 1), output(n);
    for (bool clean : {false, true}) {
        ExpandBuffers b;
        tracked_size = n * sizeof(int32_t);
        full_volume_allocations = 0;
        track_allocations = true;
        if (clean) expand_labels_clean_inplace(image.data(), b, shape, pool, 1, 1);
        else expand_labels_lp<1>(image.data(), output.data(), b, shape, pool, 1);
        track_allocations = false;
        // Standard expansion owns labels in the caller output and needs
        // only distance scratch. Clean expansion also needs working labels.
        assert(full_volume_allocations == (clean ? 2 : 1));
        const int32_t* actual = clean ? b.lbl() : output.data();
        assert(std::equal(image.begin(), image.end(), actual));
    }
}

static void check_wide_clean(ForkJoinPool& pool) {
    std::mt19937 rng(49);
    for (bool wrap : {false, true}) {
        for (const auto& shape : std::vector<std::vector<int64_t>>{
                {7, 9}, {4, 5, 6}, {3, 4, 3, 5}}) {
            int64_t total = 1;
            for (auto n : shape) total *= n;
            for (int trial = 0; trial < 12; ++trial) {
                std::vector<int32_t> image(total);
                for (auto& v : image) v = rng() % 5 == 0 ? 1 + rng() % 4 : 0;
                ExpandBuffers narrow;
                expand_labels_clean_inplace(image.data(), narrow, shape, pool, 2, 2, wrap);
                auto wide_labels = image;
                std::vector<int64_t> distances(total);
                for (int ax = static_cast<int>(shape.size()) - 1; ax >= 0; --ax) {
                    l2_sweep_axis_wide(wide_labels.data(), distances.data(), shape,
                                       ax, pool, 2, wrap);
                    if (shape.size() - ax >= 2) {
                        std::vector<int> axes;
                        for (int d = ax; d < static_cast<int>(shape.size()); ++d) axes.push_back(d);
                        bridge_check_subspace_nd(wide_labels.data(), distances.data(),
                                                  shape, axes, &pool, 2, nullptr, wrap);
                    }
                }
                for (int64_t i = 0; i < total; ++i) {
                    assert(wide_labels[i] == narrow.lbl()[i]);
                    if (wide_labels[i]) assert(distances[i] == narrow.dist()[i]);
                }
            }
        }
    }
}

template <ReduceMode Mode>
static void check_weights(ForkJoinPool& pool) {
    const std::vector<int64_t> shape{4, 5};
    std::vector<int32_t> image(20);
    std::vector<int64_t> dist(20);
    for (int i = 0; i < 20; ++i) {
        image[i] = i % 5;
        dist[i] = int64_t{i + 1} * 1000000000;
    }
    for (bool wrap : {false, true}) for (int radius : {1, 2}) {
        std::map<std::pair<int32_t, int32_t>, std::vector<double>> expected;
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 5; ++x) {
            for (int dy = 0; dy <= radius; ++dy) for (int dx = -radius; dx <= radius; ++dx) {
                if (dy == 0 && dx <= 0) continue;
                int yy = y + dy, xx = x + dx;
                if (wrap) { yy %= 4; xx = (xx + 5) % 5; }
                else if (yy >= 4 || xx < 0 || xx >= 5) continue;
                int i = y * 5 + x, j = yy * 5 + xx;
                if (!image[i] || !image[j] || image[i] == image[j]) continue;
                auto pair = std::minmax(image[i], image[j]);
                expected[pair].push_back(static_cast<double>(dist[i]) + dist[j]);
            }
        }
        std::vector<double> primary;
        std::vector<int32_t> counts;
        auto pairs = find_pairs_weighted_nd_unpadded<int32_t, Mode>(
            image.data(), dist.data(), shape, 2, 128, 2, pool, wrap,
            primary, counts, radius);
        assert(pairs.size() == expected.size());
        assert(counts.size() == pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) {
            auto values = expected.at(pairs[i]);
            assert(counts[i] == static_cast<int32_t>(values.size()));
            if constexpr (Mode != ReduceMode::Count) {
                double value = 0;
                if constexpr (Mode == ReduceMode::Min) value = *std::min_element(values.begin(), values.end());
                else if constexpr (Mode == ReduceMode::Max) value = *std::max_element(values.begin(), values.end());
                else for (double v : values) {
                    if constexpr (Mode == ReduceMode::Mean) value += v;
                    else value += 1.0 / (1.0 + v);
                }
                assert(std::abs(primary[i] - value) <= std::abs(value) * 1e-12);
            }
        }
    }
}

static void check_binary_boundaries() {
    const std::vector<int64_t> shape{5, 5};
    std::vector<uint8_t> image(25, 1);
    image[0] = image[1] = image[12] = 0;
    std::unique_ptr<bool[]> output(new bool[25]);
    for (int conn : {1, 2}) for (int rounds : {0, 1, 5}) {
        delete_spurs_nd(image.data(), output.get(), shape, 10000, conn, 2, rounds);
        assert(!output[0] && !output[1] && output[12]);
    }
    for (int rank : {16, 32, 64}) {
        const std::vector<int64_t> singleton_shape(rank, 1);
        delete_spurs_nd(image.data(), output.get(), singleton_shape, 10000, rank, rank, 5);
        assert(!output[0]);
    }
}

static void check_clique_bounds() {
    // Exhaust every simple graph on five vertices against subset enumeration.
    // Includes a triangle plus isolates, which previously overread obsolete
    // clique-member tracking because the root vertex was never recorded.
    constexpr int n = 5;
    for (unsigned graph = 0; graph < (1u << 10); ++graph) {
        bool adjacent[n][n] = {};
        unsigned bit = 0;
        for (int u = 0; u < n; ++u) for (int v = u + 1; v < n; ++v)
            adjacent[u][v] = adjacent[v][u] = (graph >> bit++) & 1;
        std::vector<int32_t> indptr{0}, indices;
        for (int u = 0; u < n; ++u) {
            for (int v = 0; v < n; ++v) if (adjacent[u][v]) indices.push_back(v);
            indptr.push_back(static_cast<int32_t>(indices.size()));
        }
        int exact = 0;
        for (unsigned subset = 1; subset < (1u << n); ++subset) {
            bool clique = true;
            int count = 0;
            for (int u = 0; u < n; ++u) if ((subset >> u) & 1) {
                ++count;
                for (int v = u + 1; v < n; ++v)
                    if (((subset >> v) & 1) && !adjacent[u][v]) clique = false;
            }
            if (clique) exact = std::max(exact, count);
        }
        assert(clique_lower_bound(n, indptr.data(), indices.data()) == exact);
        const int bounded = clique_lower_bound(n, indptr.data(), indices.data(), 3);
        assert(bounded <= exact && bounded >= std::min(3, exact));
        // An already expired budget must stop even a shallow search.
        WorkBudget tiny{0};
        assert(clique_lower_bound(n, indptr.data(), indices.data(), 0, &tiny) == 1);
    }
    // Cross a 64-bit adjacency word boundary with known clique numbers.
    for (int family = 0; family < 3; ++family) {
        constexpr int count = 65;
        std::vector<int32_t> indptr{0}, indices;
        for (int u = 0; u < count; ++u) {
            for (int v = 0; v < count; ++v) {
                const bool edge = family == 0 ? u != v :
                    family == 1 ? (u < 32) != (v < 32) :
                    (u + 1) % count == v || (v + 1) % count == u;
                if (edge) indices.push_back(v);
            }
            indptr.push_back(static_cast<int32_t>(indices.size()));
        }
        assert(clique_lower_bound(count, indptr.data(), indices.data()) ==
               (family == 0 ? count : 2));
    }
    // Random graphs up to 14 vertices against subset enumeration, dense
    // enough that neighborhoods overlap in many ways.
    std::mt19937 rng(11);
    for (int trial = 0; trial < 400; ++trial) {
        const int count = 6 + trial % 9;
        const unsigned density = 30 + trial % 50;
        std::vector<std::vector<bool>> adjacent(count, std::vector<bool>(count));
        for (int u = 0; u < count; ++u) for (int v = u + 1; v < count; ++v)
            adjacent[u][v] = adjacent[v][u] = rng() % 100 < density;
        std::vector<int32_t> indptr{0}, indices;
        for (int u = 0; u < count; ++u) {
            for (int v = 0; v < count; ++v) if (adjacent[u][v]) indices.push_back(v);
            indptr.push_back(static_cast<int32_t>(indices.size()));
        }
        int exact = 0;
        for (unsigned subset = 1; subset < (1u << count); ++subset) {
            const int size = __builtin_popcount(subset);
            if (size <= exact) continue;
            bool clique = true;
            for (int u = 0; u < count && clique; ++u) if ((subset >> u) & 1)
                for (int v = u + 1; v < count; ++v)
                    if (((subset >> v) & 1) && !adjacent[u][v]) { clique = false; break; }
            if (clique) exact = size;
        }
        assert(clique_lower_bound(count, indptr.data(), indices.data()) == exact);
        const int bounded = clique_lower_bound(count, indptr.data(), indices.data(), 3);
        assert(bounded <= exact && bounded >= std::min(3, exact));
        // Above the floor the answer stays exact; at or below it, any
        // result must still be a real clique size.
        for (int floor = 0; floor <= count; ++floor) {
            const int floored = clique_lower_bound(count, indptr.data(), indices.data(), 0, nullptr, floor);
            assert(floored <= exact);
            if (exact > floor) assert(floored == exact);
        }
    }
    // A sparse graph far larger than an N x N matrix allows: a ring
    // lattice (clique number 3) with a 7-clique planted at the end.
    {
        constexpr int32_t count = 30000;
        std::vector<std::vector<int32_t>> nbrs(count);
        auto link = [&](int32_t a, int32_t b) { nbrs[a].push_back(b); nbrs[b].push_back(a); };
        for (int32_t u = 0; u < count; ++u) {
            link(u, (u + 1) % count);
            link(u, (u + 2) % count);
        }
        for (int32_t a = count - 7; a < count; ++a)
            for (int32_t b = a + 3; b < count; ++b) link(a, b);
        std::vector<int32_t> indptr{0}, indices;
        for (auto& row : nbrs) {
            indices.insert(indices.end(), row.begin(), row.end());
            indptr.push_back(static_cast<int32_t>(indices.size()));
        }
        assert(clique_lower_bound(count, indptr.data(), indices.data()) == 7);
        assert(clique_lower_bound(count, indptr.data(), indices.data(), 5) >= 5);
        WorkBudget tiny{0};
        assert(clique_lower_bound(count, indptr.data(), indices.data(), 0, &tiny) == 1);
        assert(clique_lower_bound(count, indptr.data(), indices.data(), 0, nullptr, 4) == 7);
        assert(clique_lower_bound(count, indptr.data(), indices.data(), 0, nullptr, 7) <= 7);
    }
}

static void check_compact_palette_equivalence() {
    std::mt19937 rng(419);
    const int n = 79;
    std::vector<int32_t> ip{0}, ix;
    for (int u = 0; u < n; ++u) {
        for (int v = 0; v < n; ++v)
            if (u != v && ((u * 37 + v * 37) % 7 < 4)) ix.push_back(v);
        ip.push_back(static_cast<int32_t>(ix.size()));
    }
    std::vector<double> weights(ix.size());
    for (auto& w : weights) w = 1 + rng() % 11;
    for (int k : {1, 4, 7, 31, 32, 63}) {
        std::vector<double> palette((k + 1) * (k + 1));
        for (auto& d : palette) d = rng() % 100;
        for (int offset : {0, 3, 15}) for (bool wp : {false, true}) {
            for (int objective : {-1, 0, 1}) {
                std::vector<uint8_t> compact, wide;
                const bool a = color_graph_csr_legacy_impl<64>(ip.data(), ix.data(), n,
                    k, 10, offset, n * 6, compact, wp, weights.data(), palette.data(), objective);
                const bool b = color_graph_csr_legacy_impl<256>(ip.data(), ix.data(), n,
                    k, 10, offset, n * 6, wide, wp, weights.data(), palette.data(), objective);
                assert(a == b && compact == wide);
            }
        }
    }
}

static void check_large_palettes() {
    for (int k : {31, 32, 63, 64, 255}) {
        // An impossible clique exercises the all-colors-present counter
        // path as well as initialization, unlike an easy large palette.
        const int n = k + 1;
        std::vector<int32_t> ip{0}, ix;
        for (int u = 0; u < n; ++u) {
            for (int v = 0; v < n; ++v) if (u != v) ix.push_back(v);
            ip.push_back(static_cast<int32_t>(ix.size()));
        }
        std::vector<uint8_t> colors;
        color_graph_csr_legacy(ip.data(), ix.data(), n, k, 10, 0, n * 3, colors);
        assert(colors.size() == static_cast<size_t>(n));
        for (auto c : colors) assert(c >= 1 && c <= k);
        assert(!repair_coloring(ip.data(), ix.data(), n, k, 2, colors));

        // The central vertex's only legal improving move uses color k.
        std::vector<int32_t> src, dst;
        for (int v = 1; v < k - 1; ++v) { src.push_back(0); dst.push_back(v); }
        build_csr_from_pairs(src.data(), dst.data(), k, k - 2, ip, ix);
        colors.assign(k, static_cast<uint8_t>(k - 1));
        for (int v = 1; v < k - 1; ++v) colors[v] = static_cast<uint8_t>(v);
        std::vector<int32_t> sp, sx;
        const int32_t a = 0, b = k - 1;
        build_csr_from_pairs(&a, &b, k, 1, sp, sx);
        double penalty = 1;
        assert(single_vertex_pass(colors.data(), k, ip.data(), ix.data(),
            sp.data(), sx.data(), nullptr, k, penalty));
        assert(colors[0] == k && penalty == 0);
        assert(!has_conflict_csr(ip.data(), ix.data(), k, colors.data()));
    }

    // Escalating a weighted palette must not read past the supplied table.
    const int32_t src[] = {0, 0, 1}, dst[] = {1, 2, 2};
    const double pair_weights[] = {1, 1, 1};
    std::vector<int32_t> ip, ix;
    std::vector<double> weights;
    build_csr_from_pairs_weighted(src, dst, pair_weights, 3, 3, ip, ix, weights);
    const double palette[] = {0, 0, 0, 0, 0, 1, 0, 1, 0};
    ForkJoinPool pool(2);
    for (int mode : {0, 1}) {
        std::vector<uint8_t> colors;
        int conflicts = -1;
        const int used = pick_coloring(3, 3, 2, 2, 10, mode,
            weights.data(), palette, 1, ip, ix,
            std::vector<int32_t>(src, src + 3), std::vector<int32_t>(dst, dst + 3),
            colors, conflicts, pool);
        assert(used == 3 && conflicts == 0);
    }
}

static void check_sparse_formatting() {
    ForkJoinPool pool(1);
    for (bool first_seen : {false, true}) {
        std::vector<int32_t> labels{INT32_MIN, INT32_MAX, 0, INT32_MAX};
        const int count = first_seen
            ? format_labels_inplace_first_seen(labels.data(), labels.size(), pool, 1)
            : format_labels_inplace(labels.data(), labels.size(), pool, 1);
        assert(count == 2);
        const std::vector<int32_t> expected = first_seen
            ? std::vector<int32_t>{0, 1, 2, 1} : std::vector<int32_t>{0, 2, 1, 2};
        assert(labels == expected);
    }
}

static void check_fast_spurs() {
    ForkJoinPool pool(4);
    std::mt19937 rng(723);
    for (const auto& shape : {std::vector<int64_t>{9}, {7, 8}, {4, 5, 6},
                              {1, 96, 128}, std::vector<int64_t>(40, 1)}) {
        int64_t total = 1;
        for (auto n : shape) total *= n;
        std::vector<int32_t> input(total);
        for (auto& v : input) v = rng() % 5 == 0 ? 0 : 1;
        for (int threads : {1, 4}) for (int threshold : {-1, 0, 1, 3, 128}) {
            for (int rounds : {0, 1, 2, 5, -1}) {
                auto actual = input, expected = input;
                std::vector<uint8_t> counts(total);
                compute_face_count_nd(actual.data(), counts.data(), shape, &pool, threads);
                const auto removed = despur_via_face_count_nd(actual.data(), counts.data(),
                    shape, threshold, &pool, threads, rounds);
                const auto expected_removed = delete_spurs_labels_nd_inplace(expected.data(),
                    shape, threshold, rounds, &pool, threads, false);
                assert(actual == expected);
                assert(removed == expected_removed);
            }
        }
    }
}

static void check_thin_spur_allocations() {
    const std::vector<int64_t> shape(12, 2);
    std::vector<int32_t> image(4096, 1);
    allocated_bytes = 0;
    track_allocations = true;
    const auto removed = delete_spurs_labels_nd_inplace(image.data(), shape,
        1, 3, nullptr, 1, true);
    track_allocations = false;
    assert(removed == 0);
    // Scratch scales with pixels and rank, without a 3^rank offset table.
    assert(allocated_bytes < image.size() * 8);
}

static void check_soft_endpoint_bounds() {
    const int32_t edges[] = {INT32_MIN, 2, 1, INT32_MAX, 1, 2};
    std::vector<int32_t> indptr, indices;
    std::vector<float> weights;
    build_soft_csr(2, 3, edges, nullptr, indptr, indices, weights);
    assert((indptr == std::vector<int32_t>{0, 1, 2}));
    assert((indices == std::vector<int32_t>{1, 0}));
}

static void check_work_budget() {
    const int32_t ip[] = {0, 2, 4, 6}, ix[] = {1, 2, 0, 2, 0, 1};
    std::vector<uint8_t> colors(3, 1);
    // A spent budget stops infeasible searches before their iteration limit.
    WorkBudget none{0};
    assert(!evict_search(ip, ix, 3, 2, colors, 1, none));
    assert(clique_lower_bound(3, ip, ix, 0, &none) == 1);
    assert(none.left == 0);
    // One that runs out midway stops at the same step every time.
    std::vector<int32_t> all_ip{0}, all_ix;   // 12 vertices, every pair joined
    for (int32_t u = 0; u < 12; ++u) {
        for (int32_t v = 0; v < 12; ++v) if (v != u) all_ix.push_back(v);
        all_ip.push_back(static_cast<int32_t>(all_ix.size()));
    }
    int64_t left[2];
    for (int64_t& l : left) {
        WorkBudget some{200000};
        colors.assign(12, 1);
        assert(!evict_search(all_ip.data(), all_ix.data(), 12, 4, colors, 1, some));
        assert(some.spent());
        l = some.left;
    }
    assert(left[0] == left[1]);
}

static void check_evict_search() {
    // Queue: highest level first, then lowest rank, across word boundaries.
    WaitingVertices waiting(10000, 3);
    assert(waiting.top() == -1);
    for (int32_t r : {9999, 4096, 70, 63}) waiting.add(2, r);
    waiting.add(1, 0);
    std::vector<int32_t> seen;
    waiting.first(2, 3, [&](int32_t r) { seen.push_back(r); });
    assert(waiting.top() == 2 && (seen == std::vector<int32_t>{63, 70, 4096}));
    for (int32_t r : {63, 70, 4096, 9999}) waiting.remove(2, r);
    assert(waiting.top() == 1);

    // Random graphs that have a k-coloring, from nothing and from a bad start.
    std::mt19937 rng(3);
    for (int k : {2, 3, 4, 7, 40}) for (int n : {1, 50, 400}) for (bool bad : {false, true}) {
        std::vector<int32_t> src, dst, ip, ix;
        for (int32_t a = 0; a < n; ++a) for (int32_t b = a + 1; b < n; ++b)
            if (a % k != b % k && rng() % 100 < 4) { src.push_back(a); dst.push_back(b); }
        build_csr_from_pairs(src.data(), dst.data(), n, static_cast<int32_t>(src.size()), ip, ix);
        std::vector<uint8_t> colors(static_cast<size_t>(n), bad ? 1 : 0);
        WorkBudget budget{100 * WORK_PER_MS};
        const bool found = evict_search(ip.data(), ix.data(), n, k, colors, 5, budget);
        assert(found || k <= 4);  // the small ones can be hard on purpose
        assert(!has_conflict_csr(ip.data(), ix.data(), n, colors.data()));
        for (uint8_t c : colors) assert(c <= k && (c || !found));
    }
}

static void check_search_coloring() {
    // The lowest success wins on any number of threads.
    ForkJoinPool pool(4);
    for (bool parallel : {false, true}) {
        for (int round = 0; round < 50; ++round)
            assert(lowest_success(pool, parallel, 40, [](int i, const std::atomic<bool>&) { return i % 7 == 5; }) == 5);
        assert(lowest_success(pool, parallel, 40, [](int, const std::atomic<bool>&) { return false; }) == -1);
    }

    // K4 with a path hanging off it: only the K4 is left to search with 3 colors.
    const int32_t src[] = {0, 0, 0, 1, 1, 2, 3, 4}, dst[] = {1, 2, 3, 2, 3, 3, 4, 5};
    std::vector<int32_t> ip, ix;
    build_csr_from_pairs(src, dst, 6, 8, ip, ix);
    const SmallestLast last(ip.data(), ix.data(), 6);
    assert(last.can_wait(1) == 0 && last.can_wait(3) == 2 && last.can_wait(4) == 6);
    assert(last.order[0] == 5 && last.order[1] == 4);
    assert((last.core == std::vector<int32_t>{1, 1, 3, 3, 3, 3}));
    std::vector<uint8_t> colors{1, 2, 3, 4, 1, 2};
    const std::vector<uint8_t> before = colors;
    assert(!search_coloring(ip.data(), ix.data(), 6, 3, last, WORK_PER_MS, pool, false, colors));
    assert(colors == before);
    colors.assign(6, 1);
    assert(search_coloring(ip.data(), ix.data(), 6, 4, last, WORK_PER_MS, pool, false, colors));
    assert(!has_conflict_csr(ip.data(), ix.data(), 6, colors.data()));
}

// A graph is said to need more than k colors only if it does.
static void check_too_few_colors() {
    std::mt19937 rng(11);
    int proven = 0, needed = 0;
    for (int round = 0; round < 4000; ++round) {
        const int32_t n = 4 + round % 7;
        const uint32_t dense = 3 + rng() % 7;
        std::vector<int32_t> a, b, ip, ix, price(static_cast<size_t>(n));
        for (int32_t u = 0; u < n; ++u)
            for (int32_t v = u + 1; v < n; ++v)
                if (rng() % 10 < dense) { a.push_back(u); b.push_back(v); }
        for (int32_t& p : price) p = static_cast<int32_t>(16 + rng() % 4);
        build_csr_from_pairs(a.data(), b.data(), n, static_cast<int32_t>(a.size()), ip, ix);
        for (int k = 2; k <= 4; ++k) {
            // Go through all k^n colorings.
            int64_t all = 1;
            for (int32_t u = 0; u < n; ++u) all *= k;
            bool colorable = false;
            std::vector<int> c(static_cast<size_t>(n), 0);
            for (int64_t i = 0; i < all && !colorable; ++i) {
                colorable = true;
                for (size_t e = 0; e < a.size() && colorable; ++e) colorable = c[a[e]] != c[b[e]];
                for (int32_t u = 0; u < n && ++c[u] == k; ++u) c[u] = 0;
            }
            WorkBudget enough{WORK_PER_MS}, little{40};
            const bool proof = too_few_colors(ip.data(), ix.data(), n, k, price, enough);
            assert(!(proof && colorable));
            assert(!(too_few_colors(ip.data(), ix.data(), n, k, price, little) && colorable));
            proven += proof;
            needed += !colorable;
        }
    }
    // All are found but those in a part that is not connected to the start.
    assert(needed > 1000 && proven > needed * 95 / 100);

    // More vertices than are looked at, and as many colors as fit.
    for (int32_t n : {5, 64, 65, 200}) {
        std::vector<int32_t> a, b, ip, ix;
        for (int32_t u = 0; u < n; ++u) for (int32_t v = u + 1; v < n; ++v) { a.push_back(u); b.push_back(v); }
        build_csr_from_pairs(a.data(), b.data(), n, static_cast<int32_t>(a.size()), ip, ix);
        const std::vector<int32_t> price(static_cast<size_t>(n), 16);
        for (int k : {1, 4, 5, 62, 63, 64, 255}) {
            WorkBudget budget{WORK_PER_MS};
            assert(too_few_colors(ip.data(), ix.data(), n, k, price, budget) == (k < 63 && k < n));
        }
    }
}

static void check_corner_colors() {
    // A grid of cells: those that share a side are hard neighbors, those that
    // meet at a corner soft ones. Four colors keep all of them apart.
    ForkJoinPool pool(4);
    for (int32_t side : {2, 20, 100}) {
        const int32_t n = side * side;
        std::vector<int32_t> hard_a, hard_b, soft_a, soft_b, ip, ix, sp, sx;
        for (int32_t y = 0; y < side; ++y) for (int32_t x = 0; x < side; ++x) {
            const int32_t u = y * side + x;
            if (x + 1 < side) { hard_a.push_back(u); hard_b.push_back(u + 1); }
            if (y + 1 < side) { hard_a.push_back(u); hard_b.push_back(u + side); }
            if (y + 1 == side) continue;
            if (x + 1 < side) { soft_a.push_back(u); soft_b.push_back(u + side + 1); }
            if (x > 0) { soft_a.push_back(u); soft_b.push_back(u + side - 1); }
        }
        build_csr_from_pairs(hard_a.data(), hard_b.data(), n, static_cast<int32_t>(hard_a.size()), ip, ix);
        build_csr_from_pairs(soft_a.data(), soft_b.data(), n, static_cast<int32_t>(soft_a.size()), sp, sx);
        const std::vector<float> weights(sx.size(), 1.0f);
        std::vector<uint8_t> colors(static_cast<size_t>(n));
        for (int32_t u = 0; u < n; ++u) colors[u] = static_cast<uint8_t>(1 + (u / side + u % side) % 2);
        const std::vector<uint8_t> two = colors;
        // Two colors cannot do it, and then the valid coloring at hand stays.
        assert(settle_soft_edges(colors, n, ip, ix, sp, sx, weights, 2, pool) == static_cast<double>(soft_a.size()));
        assert(colors == two);
        assert(settle_soft_edges(colors, n, ip, ix, sp, sx, weights, 4, pool) == 0.0);
        assert(!has_conflict_csr(ip.data(), ix.data(), n, colors.data()));
        assert(!has_conflict_csr(sp.data(), sx.data(), n, colors.data()));
        // The soft edges may come in any order.
        std::vector<int32_t> other = sx;
        for (int32_t u = 0; u < n; ++u) std::reverse(other.begin() + sp[u], other.begin() + sp[u + 1]);
        std::vector<uint8_t> again = two;
        settle_soft_edges(again, n, ip, ix, sp, other, weights, 4, pool);
        assert(again == colors);
    }
}

// Remembering which chains were ruled out saves walks and changes nothing else.
static void check_ruled_out_chains() {
    std::mt19937 rng(7);
    int flips = 0;
    for (int round = 0; round < 60; ++round) {
        const int32_t n = 20 + static_cast<int32_t>(rng() % 400);
        const int n_colors = 4 + round % 5;
        std::vector<int32_t> a[2], b[2], ip, ix, sp, sx;
        std::vector<uint8_t> colors(static_cast<size_t>(n));
        for (uint8_t& c : colors) c = static_cast<uint8_t>(1 + rng() % static_cast<uint32_t>(n_colors));
        std::set<std::pair<int32_t, int32_t>> used;
        for (int32_t e = 0; e < n * (1 + round % 4); ++e) {
            int32_t u = static_cast<int32_t>(rng() % static_cast<uint32_t>(n));
            int32_t v = std::min(n - 1, u + 1 + static_cast<int32_t>(rng() % 24));
            if (u == v || !used.insert({u, v}).second) continue;
            const int soft = colors[u] == colors[v] || rng() % 4 == 0;
            a[soft].push_back(u);
            b[soft].push_back(v);
        }
        build_csr_from_pairs(a[0].data(), b[0].data(), n, static_cast<int32_t>(a[0].size()), ip, ix);
        build_csr_from_pairs(a[1].data(), b[1].data(), n, static_cast<int32_t>(a[1].size()), sp, sx);
        const std::vector<float> weights(sx.size(), 1.0f);
        for (int cap : {4, 64}) {
            std::vector<uint8_t> plain = colors, fast = colors;
            std::vector<int32_t> stamps[2], queues[2];
            int32_t stamp[2] = {0, 0};
            RuledOutChains ruled_out(n, n_colors, ip.data(), ix.data(), sp.data(), sx.data());
            const double start = soft_total_penalty(colors.data(), n, sp.data(), sx.data(), weights.data());
            double left[2] = {start, start};
            for (int pass = 0; pass < 6; ++pass) {
                const bool more = kempe_chain_pass(plain.data(), n, ip.data(), ix.data(), sp.data(), sx.data(), weights.data(),
                                                   n_colors, left[0], stamps[0], queues[0], stamp[0], nullptr, cap);
                const bool same = kempe_chain_pass(fast.data(), n, ip.data(), ix.data(), sp.data(), sx.data(), weights.data(),
                                                   n_colors, left[1], stamps[1], queues[1], stamp[1], nullptr, cap, &ruled_out);
                assert(more == same && plain == fast && left[0] == left[1]);
                flips += more;
                // Colors may also change between passes.
                for (int k = 0; k < 3; ++k) {
                    const int32_t u = static_cast<int32_t>(rng() % static_cast<uint32_t>(n));
                    const uint64_t free = ~hard_color_mask64(u, plain.data(), ip.data(), ix.data())
                        & ((uint64_t{1} << (n_colors + 1)) - 2);
                    if (free) plain[u] = fast[u] = static_cast<uint8_t>(ctz_u64(free));
                }
                left[0] = left[1] = soft_total_penalty(plain.data(), n, sp.data(), sx.data(), weights.data());
            }
            assert(!has_conflict_csr(ip.data(), ix.data(), n, fast.data()));
        }
    }
    assert(flips > 100);
}

// Blocks far smaller than those in use, so that much happens where they meet.
static void check_blocks() {
    // Names are the cheapest of all ways to hand them out.
    std::mt19937 dice(5);
    for (int k = 2; k <= 5; ++k) for (int round = 0; round < 50; ++round) {
        std::vector<int64_t> cost(static_cast<size_t>(k * k));
        for (int64_t& c : cost) c = dice() % 20;
        auto price = [&](const std::vector<uint8_t>& names) {
            int64_t sum = 0;
            for (int c = 0; c < k; ++c) sum += cost[c * k + names[c]];
            return sum;
        };
        std::vector<uint8_t> names(static_cast<size_t>(k));
        std::iota(names.begin(), names.end(), uint8_t{0});
        int64_t least = price(names);
        while (std::next_permutation(names.begin(), names.end())) least = std::min(least, price(names));
        std::vector<uint8_t> found = cheapest_names(cost, k);
        assert(price(found) == least);
        std::sort(found.begin(), found.end());
        std::iota(names.begin(), names.end(), uint8_t{0});
        assert(found == names);
    }
    std::mt19937 rng(11);
    ForkJoinPool one(1), four(4);
    int cut = 0, walked = 0;
    for (int round = 0; round < 60; ++round) {
        // Vertices on a line with neighbors up to ``reach`` away, under shuffled numbers in every other round.
        const int32_t n = 200 + static_cast<int32_t>(rng() % 1500), reach = 2 + round % 7;
        const int n_colors = 4 + round % 4;
        std::vector<int32_t> name(static_cast<size_t>(n));
        std::iota(name.begin(), name.end(), 0);
        if (round % 2) std::shuffle(name.begin(), name.end(), rng);
        std::vector<int32_t> a[2], b[2], ip, ix, sp, sx;
        for (int32_t u = 0; u < n; ++u) for (int32_t v = u + 1; v <= std::min(n - 1, u + reach); ++v) {
            const uint32_t kind = rng() % 4;
            if (kind > 1) continue;
            a[kind].push_back(name[u]);
            b[kind].push_back(name[v]);
        }
        build_csr_from_pairs(a[0].data(), b[0].data(), n, static_cast<int32_t>(a[0].size()), ip, ix);
        build_csr_from_pairs(a[1].data(), b[1].data(), n, static_cast<int32_t>(a[1].size()), sp, sx);
        std::vector<float> weights;
        compute_triangle_weights(n, sp.data(), sx.data(), weights);

        const BlockPlan plan = plan_blocks({{ip, ix}, {sp, sx}}, n, four, 60);
        assert(plan_blocks({{ip, ix}}, n, four, n / 2 + 1).blocks == 0);
        if (!plan) continue;
        ++cut;
        walked += !plan.order.empty();
        assert(plan.begin(0) == 0 && plan.begin(plan.blocks) == n && plan.middle(0) == 0 && plan.middle(plan.blocks + 1) == n);
        for (int i = 0; i <= plan.blocks; ++i) assert(plan.middle(i) <= plan.middle(i + 1));
        for (int32_t v = 0; v < n; ++v) {
            assert(plan.vertex(plan.where(v)) == v);
            assert(plan.begin(plan.block(v)) <= v && v < plan.begin(plan.block(v) + 1));
        }

        std::vector<uint8_t> colors, same;
        const int used = pick_coloring_in_blocks(plan, n_colors, 30, 10, ip, ix, colors, four);
        assert(pick_coloring_in_blocks(plan, n_colors, 30, 10, ip, ix, same, one) == used && colors == same);
        if (!used) continue;
        assert(!has_conflict_csr(ip.data(), ix.data(), n, colors.data()));
        assert(*std::max_element(colors.begin(), colors.end()) == used && *std::min_element(colors.begin(), colors.end()) == 1);

        std::vector<int32_t> corners[2], rows[2], mark(static_cast<size_t>(n), -1);
        rows[0].push_back(0);
        const bool clash = add_corners(0, n, ip, ix, sp, sx, colors, rows[0], corners[0], mark);
        assert(add_corners_in_blocks(plan, ip, ix, sp, sx, colors, rows[1], corners[1], four) == clash);
        assert(rows[0] == rows[1] && corners[0] == corners[1]);

        // Vertices that hold still do, and the rest stays valid around them.
        std::vector<uint8_t> fixed(static_cast<size_t>(n)), moved = colors;
        for (uint8_t& f : fixed) f = rng() % 5 == 0;
        const int palette = std::max(used, n_colors);
        const double before = soft_total_penalty(colors.data(), n, sp.data(), sx.data(), weights.data());
        soft_local_search(moved.data(), n, ip.data(), ix.data(), sp.data(), sx.data(), weights.data(), palette, fixed.data());
        assert(!has_conflict_csr(ip.data(), ix.data(), n, moved.data()));
        assert(soft_total_penalty(moved.data(), n, sp.data(), sx.data(), weights.data()) <= before);
        for (int32_t v = 0; v < n; ++v) assert(!fixed[v] || moved[v] == colors[v]);

        const double left = settle_soft_edges_in_blocks(plan, colors, ip, ix, sp, sx, weights, palette, four);
        assert(left == settle_soft_edges_in_blocks(plan, same, ip, ix, sp, sx, weights, palette, one) && colors == same);
        assert(left == soft_total_penalty(colors.data(), n, sp.data(), sx.data(), nullptr));
        assert(!has_conflict_csr(ip.data(), ix.data(), n, colors.data()));
    }
    assert(cut > 30 && walked > 10);
}

static void check_feature_transfers() {
    ForkJoinPool pool(4);
    const std::vector<int64_t> shape{13, 17, 19};
    const size_t size = 13 * 17 * 19;
    std::vector<int32_t> input(size, 0);
    for (size_t i = 7; i < size; i += 97) input[i] = static_cast<int32_t>(i + 1);
    for (bool clean : {false, true}) for (bool wrap : {false, true}) {
        ExpandBuffers reference, labels_only;
        if (clean) {
            expand_labels_clean_inplace(input.data(), reference, shape, pool, 4, 2, wrap, true);
            expand_labels_clean_inplace(input.data(), labels_only, shape, pool, 4, 2, wrap, false);
        } else {
            expand_labels_inplace(input.data(), reference, shape, pool, 4, wrap, true);
            expand_labels_inplace(input.data(), labels_only, shape, pool, 4, wrap, false);
        }
        assert(std::equal(reference.lbl(), reference.lbl() + size, labels_only.lbl()));
    }
    std::vector<int32_t> label{1, 2, 3, 4, 5, 6}, distance(6, 10);
    std::vector<int32_t> out(6), unused(6, -99);
    batch_transpose(label.data(), distance.data(), out.data(), unused.data(),
                    1, 2, 3, pool, 4, false);
    assert((out == std::vector<int32_t>{1, 4, 2, 5, 3, 6}));
    assert(std::all_of(unused.begin(), unused.end(), [](int32_t v) { return v == -99; }));
}

static void check_retained_feature_layout() {
    ForkJoinPool pool(4);
    for (const auto& shape : std::vector<std::vector<int64_t>>{
            {13, 17}, {5, 7, 9}, {1, 13, 1, 17}, {2, 50000}, {1, 17}}) {
        const size_t total = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
        std::vector<int32_t> input(total), restored(total), distances(total);
        for (size_t i = 3; i < total; i += 37) input[i] = static_cast<int32_t>(i + 1);
        for (bool clean : {false, true}) for (bool wrap : {false, true}) {
            ExpandBuffers reference, retained;
            std::vector<int64_t> layout;
            if (clean) {
                expand_labels_clean_inplace(input.data(), reference, shape, pool, 4, 2, wrap, true);
                expand_labels_clean_inplace(input.data(), retained, shape, pool, 4, 2, wrap, true, &layout);
            } else {
                expand_labels_inplace(input.data(), reference, shape, pool, 4, wrap, true);
                expand_labels_inplace(input.data(), retained, shape, pool, 4, wrap, true, &layout);
            }
            if (layout.size() > 1 && !retained.wide_distance()) {
                const auto rows = layout.back();
                batch_transpose(retained.lbl_T(), retained.dist_T(), restored.data(), distances.data(),
                                1, total / rows, rows, pool, 4);
                for (size_t i = 0; i < total; ++i)
                    if (restored[i]) assert(distances[i] == reference.dist()[i]);
            } else {
                std::copy_n(retained.lbl(), total, restored.data());
            }
            assert(std::equal(restored.begin(), restored.end(), reference.lbl()));
        }
    }
}

static void check_parallel_components() {
    ForkJoinPool pool(4);
    for (const auto& shape : std::vector<std::vector<int64_t>>{
            {517, 521}, {2, 513, 517}, {2, 2, 257, 263}}) {
        const size_t size = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
        std::vector<int32_t> input(size), serial(size), parallel(size), expected_sources, sources;
        std::mt19937 rng(9);
        for (auto& value : input) value = rng() % 5;
        for (int conn : {1, 2}) {
            const auto expected = cc_label_nd(input.data(), serial.data(), shape, conn);
            const auto actual = cc_label_parallel_nd(input.data(), parallel.data(), shape, conn, pool, 4);
            assert(expected == actual && serial == parallel);
            const auto expected_per_label = cc_label_per_label_nd(
                input.data(), serial.data(), shape, conn, expected_sources);
            const auto actual_per_label = cc_label_parallel_nd<int32_t, true>(
                input.data(), parallel.data(), shape, conn, pool, 4, &sources);
            assert(expected_per_label == actual_per_label && serial == parallel && expected_sources == sources);
        }
    }
}

template <typename T>
static void check_cast_sign_reduction() {
    ForkJoinPool pool(4);
    for (int64_t size : {0, 1, 499999, 500000, 500001}) {
        std::vector<T> input(static_cast<size_t>(size), T{7});
        std::vector<int32_t> output(static_cast<size_t>(size));
        std::vector<uint8_t> background(static_cast<size_t>(size));
        for (T value : {T{0}, T{-1}, static_cast<T>(INT32_MIN), T{2147483520}}) {
            if (size) input.back() = value;
            for (int threads : {1, 4}) {
                bool negative = true;
                assert((cast_with_bg<T, true>(input.data(), output.data(), background.data(),
                    size, pool, threads, &negative)));
                assert(negative == (size > 0 && value < 0));
                for (int64_t j = 0; j < size; ++j) {
                    assert(output[j] == static_cast<int32_t>(input[j]));
                    assert(background[j] == (output[j] == 0));
                }
            }
        }
    }
}

static void check_byte_formatting() {
    ForkJoinPool pool(4);
    for (int64_t size : {0, 1, 499999, 500000, 500001}) {
        std::vector<int8_t> input(static_cast<size_t>(size));
        std::vector<int32_t> expected(static_cast<size_t>(size)), actual(static_cast<size_t>(size));
        for (int64_t i = 0; i < size; ++i) {
            input[i] = static_cast<int8_t>(i % 256 - 128);
            expected[i] = input[i];
        }
        const auto count = format_labels_inplace(expected.data(), size, pool, 4);
        assert(format_byte_labels(input.data(), actual.data(), size, pool, 4) == count);
        assert(actual == expected);
        std::vector<uint8_t> background(static_cast<size_t>(size));
        bool negative = false;
        assert((cast_with_bg<int8_t, true>(input.data(), actual.data(), background.data(),
                                          size, pool, 4, &negative)));
        assert(negative == (size > 0));
    }
}

static void check_dispatch_ranges() {
    ForkJoinPool pool(4);
    std::vector<int> scratch(4);
    for (size_t items : {0, 1, 2, 5, 10, 17, 31, 65}) {
        for (size_t chunks : {0, 1, 4, 8, 16, 64}) {
            for (bool with_scratch : {false, true}) {
                std::vector<std::atomic<int>> visits(items);
                for (auto& v : visits) std::atomic_init(&v, 0);
                auto check = [&](size_t begin, size_t end) {
                    assert(begin <= end && end <= items);
                    for (size_t i = begin; i < end; ++i) ++visits[i];
                };
                if (with_scratch)
                    dispatch_parallel_with_scratch(pool, 4, items, chunks, scratch,
                        [&](int&, size_t begin, size_t end) { check(begin, end); });
                else dispatch_parallel(pool, items, chunks, check);
                for (auto& v : visits) assert(v == 1);
            }
        }
    }
    // Failure in a single-chunk dispatch must not poison the next parallel pass.
    for (bool with_scratch : {false, true}) {
        bool caught = false;
        try {
            if (with_scratch)
                dispatch_parallel_with_scratch(pool, 4, 17, 1, scratch,
                    [](int&, size_t, size_t) { throw std::runtime_error("single chunk failure"); });
            else dispatch_parallel(pool, 17, 1,
                [](size_t, size_t) { throw std::runtime_error("single chunk failure"); });
        } catch (const std::runtime_error&) { caught = true; }
        assert(caught);
        std::atomic<size_t> done{0};
        dispatch_parallel(pool, 17, 8,
            [&](size_t begin, size_t end) { done.fetch_add(end - begin); });
        assert(done == 17);
    }
    // The partition arithmetic must also work near size_t's limit,
    // without allocating or iterating over the logical item range.
    const size_t limit = std::numeric_limits<size_t>::max();
    std::atomic<size_t> covered{0};
    dispatch_parallel(pool, limit, 4, [&](size_t begin, size_t end) {
        assert(begin < end);
        covered.fetch_add(end - begin);
    });
    assert(covered == limit);
}

static void check_pool_exception_recovery() {
    for (int threads : {1, 4}) {
        ForkJoinPool pool(threads);
        for (int failure_mode = 0; failure_mode < 3; ++failure_mode) {
            std::atomic<int> calls{0};
            bool caught = false;
            try {
                pool.parallel([&]() {
                    const int call = calls.fetch_add(1);
                    if (failure_mode == 2 && call == 0) throw std::bad_alloc();
                    if (failure_mode == 0 || call == 0)
                        throw std::runtime_error("injected worker failure");
                });
            } catch (const std::runtime_error&) { caught = failure_mode != 2; }
              catch (const std::bad_alloc&) { caught = failure_mode == 2; }
            assert(caught && calls == threads);
            calls = 0;
            pool.parallel([&]() { ++calls; });
            assert(calls == threads);
        }
    }
}

// The fused scan's per-thread tables start small and grow. Hints of 1
// start every table at the floor, and a volume of 4096 distinct blocks
// holds far more pairs than that, so tables must grow, including in the
// middle of a line; the result must match a run whose tables never grow.
static void check_growing_dual_tables(ForkJoinPool& pool) {
    std::mt19937 rng(7);
    for (const std::vector<int64_t>& shape : {std::vector<int64_t>{32, 32, 32},
                                               std::vector<int64_t>{96, 80}}) {
        int64_t total = 1;
        for (int64_t e : shape) total *= e;
        std::vector<int32_t> lbl(total);
        std::vector<int32_t> ids(total);
        for (int64_t i = 0; i < total; ++i) ids[i] = int32_t(i + 1);
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int64_t i = 0; i < total; ++i) {
            int64_t block = 0, rem = i, scale = 1;
            for (int d = int(shape.size()) - 1; d >= 0; --d) {
                block += (rem % shape[d]) / 2 * scale;
                scale *= (shape[d] + 1) / 2;
                rem /= shape[d];
            }
            lbl[i] = (rng() % 8 == 0) ? 0 : ids[block];
        }
        auto sorted = [](std::vector<std::pair<int32_t, int32_t>> v) {
            std::sort(v.begin(), v.end());
            return v;
        };
        for (bool wrap : {false, true}) {
            std::vector<std::pair<int32_t, int32_t>> ref_b, ref_s;
            find_pairs_dual_nd_unpadded<int32_t>(lbl.data(), shape, 1, 1, 2, 2,
                uint64_t{1} << 22, uint64_t{1} << 22, 1, pool, wrap, ref_b, ref_s);
            assert(ref_b.size() > 2048);
            ref_b = sorted(ref_b);
            ref_s = sorted(ref_s);
            for (int threads : {1, 3, 8}) {
                std::vector<std::vector<uint64_t>> scratch;
                for (int repeat = 0; repeat < 2; ++repeat) {
                    std::vector<std::pair<int32_t, int32_t>> b, s;
                    find_pairs_dual_nd_unpadded<int32_t>(lbl.data(), shape, 1, 1, 2, 2,
                        1, 1, threads, pool, wrap, b, s, &scratch);
                    assert(sorted(b) == ref_b);
                    assert(sorted(s) == ref_s);
                }
            }
        }
    }
}

// The dual scan skips every offset whose pair must show up elsewhere. Check
// both pair sets against reading all offsets of all pixels, on random blocky
// images with thin gaps, for several kernels and for axes shorter than the
// radius.
static void check_dual_scan_is_exhaustive(ForkJoinPool& pool) {
    std::mt19937 rng(3);
    struct Kernel { int base_conn, base_radius, soft_conn, soft_radius; };
    for (const std::vector<int64_t>& shape : std::vector<std::vector<int64_t>>{
             {1, 9}, {2, 11}, {23, 31}, {3, 300}, {1, 7, 9}, {9, 11, 13}, {5, 4, 6, 7}}) {
        const int ndim = int(shape.size());
        int64_t total = 1;
        for (int64_t e : shape) total *= e;
        for (int round = 0; round < 6; ++round) {
            // Boxes painted over each other; later rounds use smaller ones
            // and more background.
            std::vector<int32_t> lbl(total, 0);
            const int boxes = int(total / (round < 3 ? 12 : 4)) + 2;
            for (int32_t b = 1; b <= boxes; ++b) {
                std::vector<int64_t> lo(ndim), hi(ndim);
                for (int d = 0; d < ndim; ++d) {
                    lo[d] = int64_t(rng() % shape[d]);
                    hi[d] = std::min<int64_t>(shape[d], lo[d] + 1 + rng() % (round < 3 ? 5 : 2));
                }
                for (int64_t i = 0; i < total; ++i) {
                    int64_t rem = i;
                    bool inside = true;
                    for (int d = ndim - 1; d >= 0; --d) {
                        inside &= rem % shape[d] >= lo[d] && rem % shape[d] < hi[d];
                        rem /= shape[d];
                    }
                    if (inside) lbl[i] = b;
                }
            }
            if (round % 3 == 2) for (int32_t& v : lbl) if (rng() % 4 == 0) v = 0;
            for (const Kernel& k : std::vector<Kernel>{{1, 1, 2, 2}, {1, 1, 1, 1}, {2, 1, 2, 2},
                                                       {1, 1, 1, 3}, {1, 2, 2, 3}, {2, 2, 2, 2},
                                                       {1, 1, ndim, 2}, {ndim, 1, ndim, 1}}) {
                const int r = k.soft_radius;
                int64_t offsets = 1;
                for (int d = 0; d < ndim; ++d) offsets *= 2 * r + 1;
                for (bool wrap : {false, true}) {
                    std::set<std::pair<int32_t, int32_t>> base, soft;
                    for (int64_t o = 0; o < offsets; ++o) {
                        std::vector<int64_t> dc(ndim);
                        int axes = 0, reach = 0;
                        int64_t rem = o;
                        for (int d = 0; d < ndim; ++d) {
                            dc[d] = rem % (2 * r + 1) - r;
                            rem /= 2 * r + 1;
                            axes += dc[d] != 0;
                            reach = std::max<int>(reach, int(std::abs(dc[d])));
                        }
                        if (axes > k.soft_conn) continue;
                        const bool in_base = axes <= k.base_conn && reach <= k.base_radius;
                        for (int64_t i = 0; i < total; ++i) {
                            int64_t j = 0, scale = 1, left = i;
                            bool inside = lbl[i] != 0;
                            for (int d = ndim - 1; d >= 0 && inside; --d) {
                                int64_t c = left % shape[d] + dc[d];
                                left /= shape[d];
                                if (wrap) c = ((c % shape[d]) + shape[d]) % shape[d];
                                inside = c >= 0 && c < shape[d];
                                j += c * scale;
                                scale *= shape[d];
                            }
                            if (!inside || !lbl[j] || lbl[i] == lbl[j]) continue;
                            (in_base ? base : soft).insert(
                                {std::min(lbl[i], lbl[j]), std::max(lbl[i], lbl[j])});
                        }
                    }
                    for (const auto& pair : base) soft.erase(pair);
                    for (int threads : {1, 3}) {
                        std::vector<std::pair<int32_t, int32_t>> b, s;
                        find_pairs_dual_nd_unpadded<int32_t>(lbl.data(), shape, k.base_conn,
                            k.base_radius, k.soft_conn, k.soft_radius, 1, 1, threads, pool, wrap, b, s);
                        std::sort(b.begin(), b.end());
                        std::sort(s.begin(), s.end());
                        assert(std::equal(b.begin(), b.end(), base.begin(), base.end()));
                        assert(std::equal(s.begin(), s.end(), soft.begin(), soft.end()));
                    }
                }
            }
        }
    }
}

static void check_pair_sort() {
    std::mt19937 rng(9);
    for (int64_t largest : {int64_t{1}, int64_t{40}, int64_t{3000}, int64_t{INT32_MAX}}) {
        for (int32_t shift : {0, 25}) {   // 25 makes some labels negative
            for (size_t n : {size_t{0}, size_t{1}, size_t{7}, size_t{5000}}) {
                std::set<std::pair<int32_t, int32_t>> want;
                for (size_t i = 0; i < n; ++i) {
                    const int32_t a = int32_t(rng() % largest) - shift, b = int32_t(rng() % largest) - shift;
                    if (a != b) want.insert({std::min(a, b), std::max(a, b)});
                }
                std::vector<std::pair<int32_t, int32_t>> pairs(want.begin(), want.end());
                std::shuffle(pairs.begin(), pairs.end(), rng);
                sort_pairs(pairs);
                assert(std::equal(pairs.begin(), pairs.end(), want.begin(), want.end()));
            }
        }
    }
}

// Slots must depend on both labels of a pair. One region touching thousands
// of cells is the case that used to send every key to a single slot.
static void check_pair_slots_spread() {
    constexpr uint64_t mask = (uint64_t{1} << 14) - 1;
    constexpr int keys = 4096;
    for (uint64_t hub : {uint64_t{1}, uint64_t{5000}, uint64_t{2000000000}}) {
        for (bool hub_is_high : {false, true}) {
            std::vector<uint8_t> used(mask + 1, 0);
            int distinct = 0;
            for (uint64_t other = 1; other <= keys; ++other) {
                const uint64_t key = hub_is_high ? (other << 32) | hub : (hub << 32) | other;
                uint8_t& slot = used[ht_slot(key, mask)];
                distinct += !slot;
                slot = 1;
            }
            // Random placement would fill about 3600 of the 16384 slots.
            assert(distinct > keys / 2);
        }
    }
}

// Splitting a line at its solid pixels must not change labels or distances.
template <bool Contig, bool Barrier>
static void check_gap_sweep() {
    std::mt19937 rng(11);
    const int64_t stride = Contig ? 1 : 3;
    for (int trial = 0; trial < 4000; ++trial) {
        const int64_t n = 1 + rng() % 90;
        std::vector<int32_t> lbl(n * stride, 0), dist(n * stride, 0);
        const unsigned solid = rng() % 11;
        for (int64_t i = 0; i < n;) {
            const int64_t run = 1 + rng() % 8;
            const bool on = rng() % 10 < solid;
            const int32_t id = 1 + static_cast<int32_t>(rng() % 5);
            for (int64_t k = 0; k < run && i < n; ++k, ++i) {
                const unsigned kind = rng() % 4;
                int32_t& l = lbl[i * stride];
                int32_t& d = dist[i * stride];
                if (on) { l = id; d = 0; }
                else if (Barrier && kind == 0) { l = 0; d = INT32_MIN; }
                else if (kind == 1) { l = 0; d = INT32_MAX / 4; }
                else { l = id; d = 1 + static_cast<int32_t>(rng() % 400); }
            }
        }
        auto ref_lbl = lbl, ref_dist = dist;
        EnvelopeScratch s;
        s.resize(static_cast<size_t>(n) + 1);
        envelope_pass_row_impl<false, Contig, Barrier>(ref_lbl.data(), ref_dist.data(), n, stride,
            s.v.data(), s.lblstk.data(), s.g.data(), s.z.data(), s.vd.data(), s.vd_sq.data());
        envelope_row_gaps<Contig, Barrier>(lbl.data(), dist.data(), n, stride,
            s.v.data(), s.lblstk.data(), s.g.data(), s.z.data(), s.vd.data(), s.vd_sq.data());
        assert(lbl == ref_lbl);
        assert(dist == ref_dist);
    }
}

// The first pass is the same envelope with every seed at distance zero.
static void check_first_pass_row() {
    std::mt19937 rng(12);
    for (int trial = 0; trial < 4000; ++trial) {
        const int64_t n = 1 + rng() % 90;
        const unsigned density = 1 + rng() % 10;
        std::vector<int32_t> lbl(n), dist(n, 7);
        for (auto& l : lbl) l = rng() % 10 < density ? 1 + static_cast<int32_t>(rng() % 5) : 0;
        std::vector<int32_t> ref_lbl(lbl), ref_dist(n, 0);
        const bool empty = std::count(lbl.begin(), lbl.end(), 0) == n;
        EnvelopeScratch s;
        s.resize(static_cast<size_t>(n) + 1);
        envelope_pass_row_impl<false, true>(ref_lbl.data(), ref_dist.data(), n, 1,
            s.v.data(), s.lblstk.data(), s.g.data(), s.z.data(), s.vd.data(), s.vd_sq.data());
        if (empty) ref_dist.assign(n, INT32_MAX / 4);
        envelope_pass0_row(lbl.data(), dist.data(), n);
        assert(lbl == ref_lbl);
        assert(dist == ref_dist);
    }
}

int main() {
    check_pair_slots_spread();
    check_pair_sort();
    check_gap_sweep<true, false>();
    check_gap_sweep<true, true>();
    check_gap_sweep<false, false>();
    check_gap_sweep<false, true>();
    check_first_pass_row();
    check_byte_formatting();
    check_cast_sign_reduction<int32_t>();
    check_cast_sign_reduction<int64_t>();
    check_cast_sign_reduction<float>();
    check_cast_sign_reduction<double>();
    check_ruled_out_chains();
    check_feature_transfers();
    check_retained_feature_layout();
    check_parallel_components();
    check_dispatch_ranges();
    check_pool_exception_recovery();
    check_evict_search();
    check_search_coloring();
    check_too_few_colors();
    check_corner_colors();
    check_blocks();
    check_work_budget();
    check_fast_spurs();
    check_thin_spur_allocations();
    check_soft_endpoint_bounds();
    check_large_palettes();
    check_compact_palette_equivalence();
    check_sparse_formatting();
    check_clique_bounds();
    check_buffers();
    check_binary_boundaries();
    check_l1_allocations();
    ForkJoinPool pool(2);
    check_wide_clean(pool);
    check_growing_dual_tables(pool);
    check_dual_scan_is_exhaustive(pool);
    check_weights<ReduceMode::Min>(pool);
    check_weights<ReduceMode::Max>(pool);
    check_weights<ReduceMode::Mean>(pool);
    check_weights<ReduceMode::Count>(pool);
    check_weights<ReduceMode::Harmonic>(pool);
    check_weights<ReduceMode::MeanInv>(pool);
}
