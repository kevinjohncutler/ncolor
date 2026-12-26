/*
 * picker.hpp: color a graph with as few colors as it can, but not fewer than
 * asked for. ncolor.label runs it on the cells that touch, ncolor.color_graph
 * on any list of edges.
 *
 *   1. A few greedy passes with the number of colors asked for (or the size
 *      of a clique, if one needs more) settle most label images.
 *   2. Otherwise color greedily with as many colors as that takes, which is
 *      always valid, and then look for a coloring with one color less until
 *      the number asked for is reached or a search fails.
 *
 * Looking for k colors, a vertex with fewer than k neighbors can wait: one
 * color is always left for it. What remains after setting those aside, again
 * and again, is searched by independent attempts. Each starts from another
 * greedy coloring and runs a tabu search and an exact search. Both either
 * finish early or hardly ever, so many short attempts beat a long one, and
 * their lengths follow the sequence 1 1 2 1 1 2 4 ... of Luby, Sinclair, and
 * Zuckerman (1993), within a constant and a logarithm of the best schedule
 * whatever the graph.
 *
 * Attempts are limited by counted work and the lowest-numbered success wins,
 * so the coloring depends on neither the thread count nor the clock.
 */

#ifndef NCOLOR_PICKER_HPP
#define NCOLOR_PICKER_HPP

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#include "bb_dsatur.hpp"
#include "clique_lb.hpp"
#include "color.hpp"
#include "tabucol.hpp"
#include "threadpool.h"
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

// The i-th term, from 1, of 1 1 2 1 1 2 4 1 1 2 1 1 2 4 8 ...
inline int64_t luby(int64_t i) {
    int64_t power = 1;
    while (2 * power - 1 < i) power *= 2;
    return i == 2 * power - 1 ? power : luby(i - (power - 1));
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

// The graph without the vertices that can be colored last.
struct ColoringCore {
    int32_t N = 0;
    std::vector<int32_t> indptr{0}, indices;
    std::vector<int32_t> vertices;   // core vertex -> graph vertex
    std::vector<int32_t> set_aside;  // graph vertices, in the order they left

    ColoringCore(const int32_t* ip, const int32_t* ix, int32_t n, int k) {
        std::vector<int32_t> left(static_cast<size_t>(n)), id(static_cast<size_t>(n), 0);
        auto drop = [&](int32_t u) { id[u] = -1; set_aside.push_back(u); };
        for (int32_t u = 0; u < n; ++u)
            if ((left[u] = ip[u + 1] - ip[u]) < k) drop(u);
        for (size_t i = 0; i < set_aside.size(); ++i)
            for (int32_t j = ip[set_aside[i]]; j < ip[set_aside[i] + 1]; ++j)
                if (id[ix[j]] == 0 && --left[ix[j]] < k) drop(ix[j]);
        for (int32_t u = 0; u < n; ++u)
            if (id[u] == 0) { id[u] = N++; vertices.push_back(u); }
        for (int32_t u : vertices) {
            for (int32_t j = ip[u]; j < ip[u + 1]; ++j)
                if (id[ix[j]] >= 0) indices.push_back(id[ix[j]]);
            indptr.push_back(static_cast<int32_t>(indices.size()));
        }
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

// Replace ``colors``, which may have conflicts or colors above k, by a valid
// coloring in 1..k. Returns false and leaves it alone if none was found.
inline bool search_coloring(const int32_t* indptr, const int32_t* indices, int32_t N, int k,
                            int rand_period, int64_t work, ForkJoinPool& pool, bool parallel,
                            std::vector<uint8_t>& colors) {
    const ColoringCore core(indptr, indices, N, k);
    const int32_t* ip = core.indptr.data();
    const int32_t* ix = core.indices.data();
    const int32_t n = core.N;
    const int64_t entries = static_cast<int64_t>(core.indices.size());

    // A length of 1 lets the tabu search move each vertex about once. The
    // exact search joins in where it can at least reach the last vertex.
    const int64_t unit = 20'000 + int64_t{300} * n;
    const int64_t exact_least = n * exact_step_work(n);
    std::vector<int64_t> length;
    for (int64_t left = work + unit; left > 0 && n > 0;) {
        const int64_t slice = std::min(left, unit * luby(static_cast<int64_t>(length.size()) + 1));
        length.push_back(slice);
        left -= slice + (slice >= exact_least && k <= EXACT_MAX_COLORS ? slice : 0) + 8 * entries + 20 * int64_t{n};
    }

    std::vector<std::vector<uint8_t>> found(length.size());
    std::atomic<bool> impossible{false};
    auto attempt = [&](int i, const std::atomic<bool>& cancel) {
        if (impossible.load(std::memory_order_relaxed)) return false;
        std::vector<uint8_t> c(static_cast<size_t>(n), 0);
        if (i == 0) {
            // Go on from the coloring at hand.
            for (int32_t u = 0; u < n; ++u) {
                const uint8_t now = colors[core.vertices[u]];
                c[u] = now <= k ? now : 0;
            }
        } else {
            WorkBudget greedy{length[i]};
            color_graph_csr_legacy(ip, ix, n, k, rand_period, i, std::max<int64_t>(entries + n, 512), c,
                                   false, nullptr, nullptr, 0, &greedy);
            repair_coloring(ip, ix, n, k, 30, c);
        }
        for (int32_t u = 0; u < n; ++u)
            if (!c[u]) c[u] = rarest_color(ip, ix, u, k, c.data());
        WorkBudget tabu{length[i]}, exact{length[i]};
        bool ok = tabucol(ip, ix, n, k, INT32_MAX, c, static_cast<uint64_t>(i) + 1, &tabu, &cancel);
        if (!ok && length[i] >= exact_least && k <= EXACT_MAX_COLORS) {
            ok = bb_dsatur(ip, ix, n, k, c, 0, &cancel, &exact, static_cast<uint64_t>(i));
            // It ran out of choices, not of work: there is no such coloring.
            if (!ok && !exact.spent() && !cancel.load(std::memory_order_relaxed)) impossible.store(true);
        }
        if (ok) found[i] = std::move(c);
        return ok;
    };
    int winner = 0;  // with nothing left to search, there is nothing to copy either
    if (n > 0) winner = lowest_success(pool, parallel, static_cast<int>(length.size()), attempt);
    if (winner < 0) return false;

    colors.assign(static_cast<size_t>(N), 0);
    for (int32_t u = 0; u < n; ++u) colors[core.vertices[u]] = found[winner][u];
    // The last to leave had fewer than k neighbors when only the core was left.
    for (size_t i = core.set_aside.size(); i-- > 0;)
        colors[core.set_aside[i]] = rarest_color(indptr, indices, core.set_aside[i], k, colors.data());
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

    // Greedy passes with k colors from a few different starts.
    auto greedy = [&](int k) {
        std::vector<double> table;
        if (weighted && de_table) {
            // Colors beyond the given table count as equally far from all.
            table.assign(static_cast<size_t>(k + 1) * (k + 1), 0.0);
            for (int c = 0; c <= std::min(k, n_colors); ++c)
                std::copy_n(de_table + static_cast<size_t>(c) * (n_colors + 1), std::min(k, n_colors) + 1,
                            table.data() + static_cast<size_t>(c) * (k + 1));
        }
        constexpr int count = 16;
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
    if (!greedy(least)) {
        const std::vector<uint8_t> first = colors;
        bool valid;
        int used = greedy_dsatur(ip, ix, N, colors, valid);
        if (!valid) used = 256;
        std::vector<int32_t> size;
        while (used > least) {
            const int k = used - 1;
            if (valid) {
                // Give up the smallest color class.
                size.assign(static_cast<size_t>(used) + 1, 0);
                for (uint8_t c : colors) ++size[c];
                const auto smallest = std::min_element(size.begin() + 1, size.end()) - size.begin();
                for (uint8_t& c : colors)
                    if (c == used || c == smallest) c = static_cast<uint8_t>(used + smallest - c);
            }
            // Most of the effort goes to the number asked for.
            const int64_t work = (k == n_colors ? 100 : 5) * WORK_PER_MS;
            if (!search_coloring(ip, ix, N, k, rand_period, work, pool, parallel, colors)) break;
            valid = true;
            used = k;
        }
        if (max_depth == 1 && used > least) {
            colors = first;
            for (int32_t u = 0; u < N; ++u)
                if (!colors[u]) colors[u] = rarest_color(ip, ix, u, least, colors.data());
        } else if (valid) {
            const std::vector<uint8_t> plain = colors;
            if (!weighted || !greedy(used)) {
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
