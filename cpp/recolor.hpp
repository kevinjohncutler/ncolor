/*
 * recolor.hpp: carry a coloring over to a slightly different graph.
 *
 * Coloring every frame of a time series or a simulation from scratch gives
 * valid but unrelated colorings, so cells flicker. Starting from the previous
 * frame's colors and repairing only what broke keeps most cells as they were
 * and costs less than a fresh search.
 */

#ifndef NCOLOR_RECOLOR_HPP
#define NCOLOR_RECOLOR_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "color.hpp"
#include "tabucol.hpp"
#include "timing.hpp"

namespace ncolor_cpp {

// On entry ``colors[v]`` is the earlier color of vertex v, or 0 for a new one.
// Returns true with a valid coloring in 1..k that changes few vertices, or
// false when k colors did not suffice within a small budget, in which case the
// caller should color from scratch. A palette with a color or two to spare
// makes both failure and long chains of changes rare.
inline bool keep_coloring(const int32_t* indptr, const int32_t* indices, int32_t N,
                          int k, std::vector<uint8_t>& colors) {
    validate_color_count(k);
    for (uint8_t& c : colors) if (c > k) c = 0;

    // 1. Move vertices in conflict, and new ones, to a color no neighbor has.
    repair_coloring(indptr, indices, N, k, /*max_passes=*/30, colors);

    // 2. A new vertex whose neighbors use every color takes the rarest one.
    for (int32_t u = 0; u < N; ++u) {
        if (colors[u]) continue;
        int32_t used[256] = {0};
        for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) ++used[colors[indices[j]]];
        colors[u] = static_cast<uint8_t>(std::min_element(used + 1, used + k + 1) - used);
    }

    // 3. For each edge still in conflict, swap two colors in the connected
    // group around one end (a Kempe chain), choosing the smallest group that
    // leaves the other end alone.
    std::vector<int32_t> stamp(static_cast<size_t>(N), 0), group, smallest;
    int32_t mark = 0;
    for (int32_t u = 0; u < N; ++u) {
        for (int32_t e = indptr[u]; e < indptr[u + 1]; ++e) {
            const int32_t v = indices[e];
            const uint8_t a = colors[u];
            if (colors[v] != a) continue;
            uint8_t swap_with = 0;
            for (int c = 1; c <= k; ++c) {
                const uint8_t b = static_cast<uint8_t>(c);
                if (b == a) continue;
                ++mark;
                group.assign(1, u);
                stamp[u] = mark;
                bool reaches_v = false;
                for (size_t i = 0; i < group.size() && !reaches_v; ++i) {
                    const int32_t x = group[i];
                    const uint8_t other = colors[x] == a ? b : a;
                    for (int32_t j = indptr[x]; j < indptr[x + 1]; ++j) {
                        const int32_t y = indices[j];
                        if (stamp[y] == mark || colors[y] != other) continue;
                        if (y == v) { reaches_v = true; break; }
                        stamp[y] = mark;
                        group.push_back(y);
                    }
                }
                if (!reaches_v && (!swap_with || group.size() < smallest.size())) {
                    swap_with = b;
                    smallest.swap(group);
                }
            }
            if (swap_with)
                for (int32_t x : smallest) colors[x] = colors[x] == a ? swap_with : a;
        }
    }
    if (!has_conflict_csr(indptr, indices, N, colors.data())) return true;

    // 4. Local search from here, with an iteration limit. The clock is only a
    // safety net for graphs far larger than the limit was chosen for.
    const int64_t deadline = steady_time_ns() + 15'000'000;
    return tabucol(indptr, indices, N, k, static_cast<int>(std::min<int64_t>(
        std::max<int64_t>(2000, 30 * static_cast<int64_t>(N)), INT32_MAX)), colors, /*seed=*/1, deadline);
}

}  // namespace ncolor_cpp

#endif  // NCOLOR_RECOLOR_HPP
