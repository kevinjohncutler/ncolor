/*
 * evict.hpp: look for a coloring with k colors.
 *
 * Color the vertex whose neighbors use the most colors, as DSATUR (Brelaz,
 * 1979) does. When they use all k, give it a color anyway and take that color
 * away from the neighbors that have it, choosing the vertex and color for
 * which that costs the least. The vertices that lost their color wait for
 * their turn again, and cost a little more from then on. So the search does
 * not circle in one place: where the same vertices keep losing, others become
 * the cheaper ones to disturb. Every edge between colored vertices is valid all
 * along, so the search is over as soon as none is waiting.
 */

#ifndef NCOLOR_EVICT_HPP
#define NCOLOR_EVICT_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "intrinsics.hpp"
#include "work_budget.hpp"

namespace ncolor_cpp {

// Vertices waiting for a color, by the number of colors their neighbors use.
// Within a level they are ordered by rank, one bit each, with a bit in
// ``summary_`` for every word that is not empty.
class WaitingVertices {
public:
    WaitingVertices(int32_t n, int k)
        : words_(static_cast<size_t>(n) / 64 + 1), groups_(words_ / 64 + 1), size_(static_cast<size_t>(k) + 1, 0),
          bits_(words_ * size_.size(), 0), summary_(groups_ * size_.size(), 0) {}

    void add(int level, int32_t rank) {
        ++size_[level];
        bits_[level * words_ + rank / 64] |= uint64_t{1} << (rank % 64);
        summary_[level * groups_ + rank / 4096] |= uint64_t{1} << (rank / 64 % 64);
    }

    void remove(int level, int32_t rank) {
        --size_[level];
        uint64_t& word = bits_[level * words_ + rank / 64];
        word &= ~(uint64_t{1} << (rank % 64));
        if (!word) summary_[level * groups_ + rank / 4096] &= ~(uint64_t{1} << (rank / 64 % 64));
    }

    // The highest level in use, or -1.
    int top() const {
        int level = static_cast<int>(size_.size()) - 1;
        while (level >= 0 && !size_[level]) --level;
        return level;
    }

    // Call visit(rank) for the first ``limit`` ranks of a level, in order.
    template <typename Visit>
    void first(int level, int limit, Visit visit) const {
        for (size_t g = 0; g < groups_; ++g)
            for (uint64_t s = summary_[level * groups_ + g]; s; s &= s - 1) {
                const size_t w = g * 64 + ctz_u64(s);
                for (uint64_t b = bits_[level * words_ + w]; b; b &= b - 1) {
                    if (limit-- <= 0) return;
                    visit(static_cast<int32_t>(w * 64) + ctz_u64(b));
                }
            }
    }

private:
    size_t words_, groups_;
    std::vector<int32_t> size_;
    std::vector<uint64_t> bits_, summary_;
};

// Work to set up a search, before it colors anything.
inline int64_t evict_setup_work(int32_t n, int k, int64_t entries) {
    return int64_t{8} * n * (k + 1) + int64_t{60} * n + 4 * entries;
}

// Work of a search that colors every vertex once and evicts none.
inline int64_t evict_pass_work(int32_t n, int k, int64_t entries) {
    return evict_setup_work(n, k, entries) + int64_t{50} * n + 6 * entries;
}

// Go on from ``colors``, 0 for none, to a valid coloring in 1..k. Of two
// neighbors with one color, one loses it first. Returns false when ``budget``
// ran out or ``cancel`` was set; ``colors`` is then valid but incomplete.
// ``seed`` draws the order of vertices with equally many neighbors, by index
// if 0, and breaks ties. How long a search takes depends heavily on it, so a
// few short ones find what one long one may not. ``prices`` receives how hard
// each vertex was fought over.
inline bool evict_search(const int32_t* indptr, const int32_t* indices, int32_t n, int k,
                         std::vector<uint8_t>& colors, uint64_t seed, WorkBudget& budget,
                         const std::atomic<bool>* cancel = nullptr,
                         std::vector<int32_t>* prices = nullptr) {
    auto degree = [&](int32_t u) { return indptr[u + 1] - indptr[u]; };
    for (int32_t u = 0; u < n; ++u)
        for (int32_t j = indptr[u]; colors[u] && j < indptr[u + 1]; ++j)
            if (colors[indices[j]] == colors[u]) colors[u] = 0;
    if (!budget.charge(evict_setup_work(n, k, indptr[n]))) return false;

    uint64_t state = (seed + 1) * 0x9e3779b97f4a7c15ULL;
    auto random = [&](int32_t below) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int32_t>(static_cast<uint32_t>(state >> 32) % static_cast<uint32_t>(below));
    };

    // Of vertices whose neighbors use equally many colors, the one with the
    // most neighbors goes first.
    std::vector<int32_t> by_rank(static_cast<size_t>(n)), rank(static_cast<size_t>(n));
    std::iota(by_rank.begin(), by_rank.end(), 0);
    if (seed)
        for (int32_t i = n; i-- > 1;) std::swap(by_rank[i], by_rank[random(i + 1)]);
    std::stable_sort(by_rank.begin(), by_rank.end(), [&](int32_t a, int32_t b) { return degree(a) > degree(b); });
    for (int32_t i = 0; i < n; ++i) rank[by_rank[i]] = i;

    // What it costs to take a vertex's color. It goes up by 1 each time, so it
    // takes 16 times to count as much as one more vertex.
    std::vector<int32_t> own;
    std::vector<int32_t>& price = prices ? *prices : own;
    price.assign(static_cast<size_t>(n), 16);

    // having[u * stride + c]: the prices of u's neighbors with color c, summed.
    // saturation[u]: how many colors they use.
    const size_t stride = static_cast<size_t>(k) + 1;
    std::vector<int32_t> having(static_cast<size_t>(n) * stride, 0), saturation(static_cast<size_t>(n), 0);
    WaitingVertices waiting(n, k);
    int32_t left = 0;
    for (int32_t u = 0; u < n; ++u) {
        for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j)
            if (const uint8_t c = colors[indices[j]]) {
                int32_t& paid = having[u * stride + c];
                saturation[u] += paid == 0;
                paid += price[indices[j]];
            }
        if (!colors[u]) { waiting.add(saturation[u], rank[u]); ++left; }
    }

    // Tell the neighbors of u that it got (change 1) or lost (-1) color c.
    auto tell = [&](int32_t u, int c, int change) {
        for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) {
            const int32_t v = indices[j];
            int32_t& paid = having[v * stride + c];
            const bool used = paid > 0;
            paid += change * price[u];
            if (used == (paid > 0)) continue;
            if (!colors[v]) waiting.remove(saturation[v], rank[v]);
            saturation[v] += change;
            if (!colors[v]) waiting.add(saturation[v], rank[v]);
        }
    };

    // The color a vertex lost last, and the step from which it may take it
    // back. Without that short wait, neighbors can go on evicting each other.
    std::vector<uint8_t> lost(static_cast<size_t>(n), 0);
    std::vector<int64_t> until(static_cast<size_t>(n), 0);

    for (int64_t step = 0; left > 0; ++step) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        const int level = waiting.top();
        int32_t u = -1;
        int c = 0;
        if (level < k) {
            waiting.first(level, 1, [&](int32_t r) { u = by_rank[r]; });
            for (c = 1; having[u * stride + c]; ++c) {}
        } else {
            int32_t looked = 0, ties = 0, least = INT32_MAX;
            waiting.first(level, 256, [&](int32_t r) {
                const int32_t v = by_rank[r];
                ++looked;
                for (int d = 1; d <= k; ++d) {
                    const int32_t cost = having[v * stride + d];
                    if (cost > least || (d == lost[v] && step < until[v])) continue;
                    if (cost < least) { least = cost; ties = 0; }
                    if (random(++ties) == 0) { u = v; c = d; }
                }
            });
            if (!budget.charge(10 + int64_t{3} * looked * k)) return false;
            if (u < 0) continue;  // every color has to wait
        }
        if (!budget.charge(50 + int64_t{6} * degree(u))) return false;

        waiting.remove(level, rank[u]);
        --left;
        colors[u] = static_cast<uint8_t>(c);
        for (int32_t j = indptr[u]; level == k && j < indptr[u + 1]; ++j) {
            const int32_t v = indices[j];
            if (colors[v] != c) continue;
            tell(v, c, -1);
            colors[v] = 0;
            ++price[v];
            waiting.add(saturation[v], rank[v]);
            ++left;
            lost[v] = static_cast<uint8_t>(c);
            until[v] = step + 1 + random(3);
            budget.charge(int64_t{6} * degree(v));
        }
        tell(u, c, 1);
    }
    return true;
}

}  // namespace ncolor_cpp

#endif  // NCOLOR_EVICT_HPP
