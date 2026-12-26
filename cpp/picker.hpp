/*
 * picker.hpp: color a graph with as few colors as it can, but not fewer than
 * asked for. ncolor.label runs it on the cells that touch, ncolor.color_graph
 * on any list of edges.
 *
 *   1. A greedy pass with the number of colors asked for (or the size of a
 *      clique, if one needs more) settles many label images.
 *   2. Otherwise color greedily with as many colors as that takes, which is
 *      always valid, and then look for a coloring with one color less until
 *      the number asked for is reached or a search fails.
 *
 * Step 2 rests on one order of the vertices: again and again, the one with the
 * fewest neighbors left goes next (Matula and Beck, 1983). Coloring greedily
 * in reverse gives the start. Looking for k colors, the vertices that had
 * fewer than k neighbors left can wait, since one color is always left for
 * them, and only the rest is searched.
 *
 * That is done by up to 16 independent tries of equal length, each an
 * evict_search with another seed. A try that works out rarely takes the work of
 * more than two passes over the graph, so each gets a few and no more. When one
 * fails, the vertices it fought over may prove that k colors are too few
 * (too_few.hpp), which stops them all. Tries are limited by counted work
 * and the lowest-numbered success wins, so the coloring depends on neither the
 * thread count nor the clock.
 */

#ifndef NCOLOR_PICKER_HPP
#define NCOLOR_PICKER_HPP

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "clique_lb.hpp"
#include "color.hpp"
#include "evict.hpp"
#include "threadpool.h"
#include "too_few.hpp"
#include "work_budget.hpp"

namespace ncolor_cpp {

// Renumber the colors actually present to a dense 1..k, preserving their
// relative order, and return k. The weighted objective picks widely separated
// palette entries and leaves the rest unused, and the soft post-pass can
// vacate a color too, so the largest index can overstate the count.
inline int densify_colors(std::vector<uint8_t>& colors, int32_t N) {
    const size_t n = std::min(static_cast<size_t>(std::max(N, 0)), colors.size());
    uint8_t remap[256] = {0};
    for (size_t i = 0; i < n; ++i) remap[colors[i]] = 1;
    remap[0] = 0;  // background
    int k = 0;
    for (int c = 1; c < 256; ++c)
        if (remap[c]) remap[c] = static_cast<uint8_t>(++k);
    for (size_t i = 0; i < n; ++i) colors[i] = remap[colors[i]];
    return k;
}

// Run attempt(i, cancel) for i in 0..count-1, on the pool if ``parallel``, and
// return the lowest i that returned true, or -1. An attempt is skipped or told
// to stop only once a lower one has succeeded, which cannot change the answer.
template <typename Attempt>
int lowest_success(ForkJoinPool& pool, bool parallel, int count, Attempt attempt) {
    std::atomic<int> next{0}, best{count};
    std::vector<std::atomic<bool>> cancel(static_cast<size_t>(count));
    for (auto& c : cancel) c.store(false, std::memory_order_relaxed);
    auto work = [&]() {
        for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < best.load(std::memory_order_relaxed);) {
            if (!attempt(i, cancel[i])) continue;
            int before = best.load(std::memory_order_relaxed);
            while (i < before && !best.compare_exchange_weak(before, i, std::memory_order_relaxed)) {}
            for (int j = i + 1; j < count; ++j) cancel[j].store(true, std::memory_order_relaxed);
        }
    };
    if (parallel && count > 1) pool.parallel(work);
    else work();
    const int winner = best.load(std::memory_order_relaxed);
    return winner < count ? winner : -1;
}

// The vertices in the order in which the one with the fewest neighbors left goes
// next. ``core`` is the most neighbors that it or any before it had left, so all
// with a core below k can be colored last when there are k colors.
struct SmallestLast {
    std::vector<int32_t> order, core;

    SmallestLast(const int32_t* indptr, const int32_t* indices, int32_t N)
        : order(static_cast<size_t>(N)), core(static_cast<size_t>(N)) {
        // ``order`` is kept sorted by neighbors left; those with d of them
        // start at begin[d].
        std::vector<int32_t> count(static_cast<size_t>(N)), place(static_cast<size_t>(N));
        int32_t most = 0;
        for (int32_t u = 0; u < N; ++u) most = std::max(most, count[u] = indptr[u + 1] - indptr[u]);
        std::vector<int32_t> begin(static_cast<size_t>(most) + 2, 0);
        for (int32_t d : count) ++begin[d + 1];
        for (int32_t d = 0; d <= most; ++d) begin[d + 1] += begin[d];
        std::vector<int32_t> next = begin;
        for (int32_t u = 0; u < N; ++u) order[place[u] = next[count[u]]++] = u;
        for (int32_t i = 0; i < N; ++i) {
            const int32_t u = order[i];
            core[i] = count[u];
            for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) {
                const int32_t v = indices[j];
                if (count[v] <= count[u]) continue;
                // Swap v with the first of its kind, which then ends one later.
                const int32_t to = begin[count[v]--]++, w = order[to];
                std::swap(order[place[v]], order[to]);
                place[w] = place[v];
                place[v] = to;
            }
        }
    }

    // How many vertices can wait when looking for k colors.
    size_t can_wait(int k) const {
        return static_cast<size_t>(std::lower_bound(core.begin(), core.end(), k) - core.begin());
    }
};

// The color in 1..k that the fewest neighbors of ``u`` have. Of those equally
// rare, the one that ``size`` counts least, if given.
inline uint8_t rarest_color(const int32_t* indptr, const int32_t* indices, int32_t u, int k,
                            const uint8_t* colors, const int32_t* size = nullptr) {
    int32_t count[256] = {0};
    for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) ++count[colors[indices[j]]];
    int best = 1;
    for (int c = 2; c <= k; ++c)
        if (count[c] < count[best] || (size && count[c] == count[best] && size[c] < size[best])) best = c;
    return static_cast<uint8_t>(best);
}

// Look for a valid coloring in 1..k with about ``work`` units of work. Returns
// false and leaves ``colors`` alone if none was found.
inline bool search_coloring(const int32_t* indptr, const int32_t* indices, int32_t N, int k,
                            const SmallestLast& last, int64_t work, ForkJoinPool& pool, bool parallel,
                            std::vector<uint8_t>& colors) {
    // The graph without the vertices that can wait.
    const size_t wait = last.can_wait(k);
    std::vector<int32_t> vertices(last.order.begin() + static_cast<std::ptrdiff_t>(wait), last.order.end());
    std::sort(vertices.begin(), vertices.end());
    const int32_t n = static_cast<int32_t>(vertices.size());
    std::vector<int32_t> id(static_cast<size_t>(N), -1), ip{0}, ix;
    for (int32_t u = 0; u < n; ++u) id[vertices[u]] = u;
    for (int32_t u : vertices) {
        for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j)
            if (id[indices[j]] >= 0) ix.push_back(id[indices[j]]);
        ip.push_back(static_cast<int32_t>(ix.size()));
    }

    // A try can at least color each vertex and evict some. It works out within
    // two passes over the graph 19 times out of 20, or else seldom at all.
    const int64_t least = 20'000 + int64_t{300} * n + evict_setup_work(n, k, ip[n]);
    const int64_t pass = evict_pass_work(n, k, ip[n]);
    const int count = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(16, work / least)));
    const int64_t each = std::max(least, std::min(work / count, 5 * pass));
    std::vector<std::vector<uint8_t>> tried(static_cast<size_t>(count));
    std::atomic<bool> impossible{false};
    const int winner = lowest_success(pool, parallel, count, [&](int i, const std::atomic<bool>& cancel) {
        std::vector<uint8_t> c(static_cast<size_t>(n), 0);
        std::vector<int32_t> prices;
        WorkBudget budget{each}, proof{each};
        if (evict_search(ip.data(), ix.data(), n, k, c, static_cast<uint64_t>(i), budget, &cancel, &prices)) {
            tried[i] = std::move(c);
            return true;
        }
        // A proof that none can succeed ends the search as a success would.
        if (cancel.load(std::memory_order_relaxed) || !too_few_colors(ip.data(), ix.data(), n, k, prices, proof)) return false;
        impossible.store(true, std::memory_order_relaxed);
        return true;
    });
    if (winner < 0 || impossible.load(std::memory_order_relaxed)) return false;

    colors.assign(static_cast<size_t>(N), 0);
    for (int32_t u = 0; u < n; ++u) colors[vertices[u]] = tried[winner][u];
    for (size_t i = wait; i-- > 0;)
        colors[last.order[i]] = rarest_color(indptr, indices, last.order[i], k, colors.data());
    return true;
}

// Give each vertex the least used of the colors free to it, so that a coloring
// made with lowest-color-first does not leave the last colors nearly unused.
inline void balance_colors(const int32_t* indptr, const int32_t* indices, int32_t N, int k,
                           std::vector<uint8_t>& colors) {
    int32_t size[256] = {0};
    for (int32_t u = 0; u < N; ++u) ++size[colors[u]];
    for (int pass = 0; pass < 2; ++pass)
        for (int32_t u = 0; u < N; ++u) {
            --size[colors[u]];
            colors[u] = rarest_color(indptr, indices, u, k, colors.data(), size);
            ++size[colors[u]];
        }
}

// Color the graph ``indptr`` / ``indices`` whose M edges are ``src`` / ``dst``.
// ``colors`` receives one color (1..result) per vertex and ``n_conflicts`` the
// number of edges with one color at both ends, 0 for a valid coloring.
//
// ``max_depth`` 1 allows no more colors than n_colors or a clique needs, so
// conflicts may remain. Otherwise they do only if 255 colors are not enough.
// ``color_mode`` 0 keeps to the calling thread, 1 always uses the pool, and -1
// does where that pays; the coloring is the same. With ``weight_obj`` nonzero
// the greedy passes prefer colors that differ much (1) or little (-1) in
// ``de_table``, (n_colors + 1)^2 entries, across edges with a large weight.
inline int pick_coloring(int32_t N, int32_t M, int n_colors, int max_depth, int rand_period, int color_mode,
                         const double* edge_weights, const double* de_table, int weight_obj,
                         const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
                         const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
                         std::vector<uint8_t>& colors, int& n_conflicts, ForkJoinPool& pool) {
    validate_coloring_budget(n_colors, max_depth);
    const int32_t* ip = indptr.data();
    const int32_t* ix = indices.data();
    const bool weighted = weight_obj != 0 && edge_weights != nullptr;
    const bool parallel = color_mode == 1 || (color_mode != 0 && static_cast<int64_t>(N) + M >= 500);

    // Greedy passes with k colors from ``count`` different starts.
    auto greedy = [&](int k, int count) {
        std::vector<double> table;
        if (weighted && de_table) {
            // Colors beyond the given table count as equally far from all.
            table.assign(static_cast<size_t>(k + 1) * (k + 1), 0.0);
            for (int c = 0; c <= std::min(k, n_colors); ++c)
                std::copy_n(de_table + static_cast<size_t>(c) * (n_colors + 1), std::min(k, n_colors) + 1,
                            table.data() + static_cast<size_t>(c) * (k + 1));
        }
        const int64_t visits = std::max<int64_t>(static_cast<int64_t>(indices.size()) + N + 1, 512);
        std::vector<std::vector<uint8_t>> tried(static_cast<size_t>(count));
        const int winner = lowest_success(pool, parallel, count, [&](int i, const std::atomic<bool>&) {
            WorkBudget budget{12 * WORK_PER_MS + 64 * visits};
            const bool finished = color_graph_csr_legacy(ip, ix, N, k, rand_period, i, visits, tried[i],
                weighted, weighted ? edge_weights : nullptr, table.empty() ? nullptr : table.data(),
                weighted ? weight_obj : 0, &budget);
            return (finished && !has_conflict_csr(ip, ix, N, tried[i].data()))
                || repair_coloring(ip, ix, N, k, 30, tried[i]);
        });
        colors.swap(tried[std::max(winner, 0)]);
        return winner >= 0;
    };

    WorkBudget clique{5 * WORK_PER_MS};
    const int least = std::min(255, std::max(n_colors, clique_lower_bound(N, ip, ix, 0, &clique, n_colors)));
    if (!greedy(least, weighted ? 16 : 1)) {
        const std::vector<uint8_t> first = colors;
        const SmallestLast last(ip, ix, N);
        colors.assign(static_cast<size_t>(N), 0);
        int used = 0;
        bool valid = true;
        for (size_t i = last.order.size(); i-- > 0;) {
            const int32_t u = last.order[i];
            bool taken[256] = {false};
            for (int32_t j = ip[u]; j < ip[u + 1]; ++j) taken[colors[ix[j]]] = true;
            int c = 1;
            while (c < 256 && taken[c]) ++c;
            if (c == 256) { valid = false; c = rarest_color(ip, ix, u, 255, colors.data()); }
            colors[u] = static_cast<uint8_t>(c);
            used = std::max(used, c);
        }
        if (!valid) used = 256;
        while (used > least) {
            const int k = used - 1;
            // Most of the effort goes to the number asked for.
            const int64_t work = (k == n_colors ? 100 : 20) * WORK_PER_MS;
            if (!search_coloring(ip, ix, N, k, last, work, pool, parallel, colors)) break;
            valid = true;
            used = k;
        }
        if (max_depth == 1 && used > least) {
            colors = first;
            for (int32_t u = 0; u < N; ++u)
                if (!colors[u]) colors[u] = rarest_color(ip, ix, u, least, colors.data());
        } else if (valid) {
            const std::vector<uint8_t> plain = colors;
            if (!weighted || !greedy(used, 16)) {
                colors = plain;
                balance_colors(ip, ix, N, used, colors);
            }
        }
    }

    n_conflicts = 0;
    for (int32_t i = 0; i < M; ++i) n_conflicts += colors[src[i]] == colors[dst[i]];
    return densify_colors(colors, N);
}

}  // namespace ncolor_cpp

#endif  // NCOLOR_PICKER_HPP
