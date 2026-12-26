/*
 * descend.hpp: color a graph that needs far more colors than were asked for.
 *
 * Trying one color more at a time is quick when a graph needs a few extra.
 * When cells have dozens or hundreds of neighbors each, every one of those
 * tries is slow, and there may be more of them than the search is allowed.
 * This goes the other way: a greedy coloring first, which is valid with
 * whatever number of colors it takes, and then one color less at a time.
 */

#ifndef NCOLOR_DESCEND_HPP
#define NCOLOR_DESCEND_HPP

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <queue>
#include <tuple>
#include <vector>

#include "tabucol.hpp"
#include "work_budget.hpp"

namespace ncolor_cpp {

// Color each vertex once with its lowest free color, always taking the one
// whose neighbors already use the most colors (DSatur without backtracking).
// Returns how many colors that took. Only when more than 255 would be needed
// is the result invalid: a vertex with no free color then takes the one its
// neighbors use least, and ``valid`` is false.
inline int greedy_dsatur(const int32_t* indptr, const int32_t* indices, int32_t N,
                         std::vector<uint8_t>& colors, bool& valid) {
    std::vector<std::bitset<256>> taken(static_cast<size_t>(N));
    std::vector<int32_t> saturation(static_cast<size_t>(N), 0);
    colors.assign(static_cast<size_t>(N), 0);
    valid = true;
    // Most saturated first, then most neighbors, then lowest index. An entry
    // whose saturation is out of date is skipped; a newer one follows it.
    std::priority_queue<std::tuple<int32_t, int32_t, int32_t>> next;
    for (int32_t u = 0; u < N; ++u) next.emplace(0, indptr[u + 1] - indptr[u], -u);
    int used = 0;
    while (!next.empty()) {
        const int32_t s = std::get<0>(next.top()), u = -std::get<2>(next.top());
        next.pop();
        if (colors[u] || s != saturation[u]) continue;
        int c = 1;
        while (c < 256 && taken[u][c]) ++c;
        if (c == 256) {
            valid = false;
            int32_t count[256] = {0};
            for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) ++count[colors[indices[j]]];
            c = static_cast<int>(std::min_element(count + 1, count + 256) - count);
        }
        colors[u] = static_cast<uint8_t>(c);
        used = std::max(used, c);
        for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) {
            const int32_t v = indices[j];
            if (colors[v] || taken[v][c]) continue;
            taken[v][c] = true;
            next.emplace(++saturation[v], indptr[v + 1] - indptr[v], -v);
        }
    }
    return used;
}

// Color with as few colors as the budget allows, but not fewer than
// ``at_least``. Returns the number used. ``valid`` is false only when 255
// colors did not suffice.
inline int color_descending(const int32_t* indptr, const int32_t* indices, int32_t N, int at_least,
                            WorkBudget budget, std::vector<uint8_t>& colors, bool& valid) {
    int used = greedy_dsatur(indptr, indices, N, colors, valid);
    std::vector<uint8_t> fewer;
    while (valid && used > at_least && !budget.spent()) {
        // Hand the smallest class to its neighbors' rarest colors, then let
        // the tabu search settle the conflicts that makes.
        std::vector<int32_t> size(static_cast<size_t>(used) + 1, 0);
        for (int32_t u = 0; u < N; ++u) ++size[colors[u]];
        const int gone = static_cast<int>(std::min_element(size.begin() + 1, size.end()) - size.begin());
        fewer = colors;
        for (int32_t u = 0; u < N; ++u) {
            if (fewer[u] == used) fewer[u] = static_cast<uint8_t>(gone);
            else if (fewer[u] == gone) fewer[u] = static_cast<uint8_t>(used);
        }
        for (int32_t u = 0; u < N; ++u) {
            if (fewer[u] != used) continue;
            int32_t count[256] = {0};
            for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) ++count[fewer[indices[j]]];
            fewer[u] = static_cast<uint8_t>(std::min_element(count + 1, count + used) - count);
        }
        if (!tabucol(indptr, indices, N, used - 1, INT32_MAX, fewer, /*seed=*/1, &budget)) break;
        colors.swap(fewer);
        --used;
    }
    return used;
}

}  // namespace ncolor_cpp

#endif  // NCOLOR_DESCEND_HPP
