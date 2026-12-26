/*
 * too_few.hpp: prove that a graph needs more than k colors.
 *
 * A search that fails says nothing about whether another would succeed. But it
 * keeps fighting over the same few vertices, and often those alone already need
 * more than k colors. So take up to 64 of them, connected and close together,
 * and go through all of their colorings, which for so few is quick or given up.
 */

#ifndef NCOLOR_TOO_FEW_HPP
#define NCOLOR_TOO_FEW_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "intrinsics.hpp"
#include "work_budget.hpp"

namespace ncolor_cpp {

// Up to 64 vertices, each with a bit, and all ways to color them.
class SmallGraph {
public:
    SmallGraph(const int32_t* indptr, const int32_t* indices, const std::vector<int32_t>& vertices, std::vector<int32_t>& bit)
        : left_(0) {
        for (size_t i = 0; i < vertices.size(); ++i) {
            bit[static_cast<size_t>(vertices[i])] = static_cast<int32_t>(i);
            left_ |= uint64_t{1} << i;
        }
        for (size_t i = 0; i < vertices.size(); ++i) {
            near_to_[i] = 0;
            for (int32_t j = indptr[vertices[i]]; j < indptr[vertices[i] + 1]; ++j)
                if (bit[static_cast<size_t>(indices[j])] >= 0) near_to_[i] |= uint64_t{1} << bit[static_cast<size_t>(indices[j])];
        }
    }

    // Whether no coloring with k < 64 colors exists. False also when the budget ran out.
    bool needs_more_than(int k, WorkBudget& budget) {
        // A vertex with fewer than k neighbors always finds a color left.
        for (uint64_t before = 0; before != left_;) {
            before = left_;
            for (uint64_t m = left_; m; m &= m - 1) {
                const int v = ctz_u64(m);
                if (popcount_u64(near_to_[v] & left_) < k) left_ &= ~(uint64_t{1} << v);
            }
        }
        if (!left_) return false;
        return !color_(left_, 0, k, budget) && !budget.spent();
    }

private:
    // Color the vertices left, of which next_to_[c] have a neighbor with color
    // c, one of ``used``. Always the one whose neighbors have the most colors,
    // as DSATUR does, and of the colors not in use only the first, since the
    // others are like it.
    bool color_(uint64_t left, int used, int k, WorkBudget& budget) {
        if (!left) return true;
        // Count the colors next to all vertices at once: bit i of digit[d] is
        // digit d of the count of vertex i.
        std::array<uint64_t, 6> digit{};
        for (int c = 0; c < used; ++c) {
            uint64_t carry = next_to_[c] & left;
            for (size_t d = 0; carry; ++d) {
                const uint64_t sum = digit[d] ^ carry;
                carry &= digit[d];
                digit[d] = sum;
            }
        }
        uint64_t most = left;
        int count = 0;
        for (int d = 6; d-- > 0;)
            if (most & digit[d]) { most &= digit[d]; count += 1 << d; }
        if (!budget.charge(15 + 2 * used + popcount_u64(most))) return true;
        if (count == k) return false;
        int v = -1, links = -1;
        for (uint64_t m = most; m; m &= m - 1) {
            const int u = ctz_u64(m), open = popcount_u64(near_to_[u] & left);
            if (open > links) { v = u; links = open; }
        }
        const uint64_t own = uint64_t{1} << v;
        for (int c = 0; c < std::min(k, used + 1); ++c) {
            const uint64_t before = c < used ? next_to_[c] : 0;
            if (before & own) continue;
            next_to_[c] = before | near_to_[v];
            const bool done = color_(left & ~own, std::max(used, c + 1), k, budget);
            next_to_[c] = before;
            if (done) return true;
        }
        return false;
    }

    uint64_t left_;
    std::array<uint64_t, 64> near_to_, next_to_;
};

// Whether some of the vertices around the one with the highest ``price`` cannot
// be colored with k colors. False if they can, or if that took too much work.
inline bool too_few_colors(const int32_t* indptr, const int32_t* indices, int32_t n, int k,
                           const std::vector<int32_t>& price, WorkBudget& budget) {
    if (n <= k || k >= 63) return false;
    // Start there, and add the vertex with the most neighbors among those taken,
    // the one with the higher price if there are several.
    std::vector<int32_t> links(static_cast<size_t>(n), 0), vertices, around;
    int32_t next = static_cast<int32_t>(std::max_element(price.begin(), price.end()) - price.begin());
    while (next >= 0) {
        vertices.push_back(next);
        links[next] = -1;
        if (vertices.size() == 64) break;
        for (int32_t j = indptr[next]; j < indptr[next + 1]; ++j) {
            const int32_t v = indices[j];
            if (links[v] < 0) continue;
            if (links[v]++ == 0) around.push_back(v);
        }
        next = -1;
        size_t kept = 0;
        for (int32_t v : around) {
            if (links[v] < 0) continue;
            around[kept++] = v;
            if (next < 0 || links[v] > links[next] || (links[v] == links[next] && (price[v] > price[next] || (price[v] == price[next] && v < next)))) next = v;
        }
        around.resize(kept);
        budget.charge(static_cast<int64_t>(kept));
    }
    std::vector<int32_t> bit(static_cast<size_t>(n), -1);
    return SmallGraph(indptr, indices, vertices, bit).needs_more_than(k, budget);
}

}  // namespace ncolor_cpp

#endif  // NCOLOR_TOO_FEW_HPP
