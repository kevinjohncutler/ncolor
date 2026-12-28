/*
 * blocks.hpp: color a large graph in blocks of neighboring vertices, many at once.
 *
 * picker.hpp and soft_color.hpp work on one core, and slow down further once a
 * graph outgrows the caches. A graph of cells is local: number the cells so that
 * neighbors are close, and most neighbors of a block of consecutive cells are in
 * that block. So each block is colored on its own, by the same code. Two blocks can
 * disagree only where they meet. Another set of blocks, shifted by half a block, has
 * those places in its middle, and settles them the same way.
 *
 * The blocks depend on the graph alone, never on the number of threads, and no
 * block reads what another one writes. The coloring is therefore the same on every
 * machine. Graphs too small for two blocks, or that do not fall apart into
 * blocks, are colored whole.
 */

#ifndef NCOLOR_BLOCKS_HPP
#define NCOLOR_BLOCKS_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

#include "dispatch.hpp"
#include "evict.hpp"
#include "picker.hpp"
#include "soft_color.hpp"
#include "threadpool.h"
#include "work_budget.hpp"

namespace ncolor_cpp {

// A block needs this many cells: fewer save no time, and where blocks meet, a few
// more pairs that nearly touch end up with one color.
constexpr int32_t BLOCK_CELLS = 30000;
constexpr int MAX_BLOCKS = 32;

// How to cut a graph. Vertices are numbered again so that neighbors are close:
// ``order`` lists them and ``place`` is where each one went. Both are empty if the
// numbers they have will do.
struct BlockPlan {
    int32_t n = 0;
    int blocks = 0;     // 0: color the graph whole
    std::vector<int32_t> order, place;

    explicit operator bool() const { return blocks > 1; }
    int32_t vertex(int32_t at) const { return order.empty() ? at : order[at]; }
    int32_t where(int32_t v) const { return place.empty() ? v : place[v]; }
    int block(int32_t at) const { return static_cast<int>(((static_cast<int64_t>(at) + 1) * blocks - 1) / n); }
    int32_t begin(int block) const { return static_cast<int32_t>(static_cast<int64_t>(n) * block / blocks); }
    // The shifted blocks 0..blocks run from middle to middle.
    int32_t middle(int block) const {
        return block <= 0 ? 0 : block > blocks ? n
            : static_cast<int32_t>((static_cast<int64_t>(begin(block - 1)) + begin(block)) / 2);
    }
};

template <typename Work>
void for_blocks(ForkJoinPool& pool, int count, Work work) {
    dispatch_parallel(pool, static_cast<size_t>(count), static_cast<size_t>(count),
                      [&](size_t b, size_t) { work(static_cast<int>(b)); });
}

// The edges of a graph: vertex u has the neighbors indices[indptr[u]..indptr[u + 1]).
struct Links {
    const std::vector<int32_t>& indptr;
    const std::vector<int32_t>& indices;
};

// Vertices in the order of a breadth-first walk along all ``graphs``, which keeps
// neighbors close. The order in which a graph lists them makes no difference.
inline std::vector<int32_t> walk_order(std::initializer_list<Links> graphs, int32_t n) {
    std::vector<int32_t> order;
    order.reserve(static_cast<size_t>(n));
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0);
    for (int32_t start = 0; start < n; ++start) {
        if (seen[start]) continue;
        seen[start] = 1;
        order.push_back(start);
        for (size_t i = order.size() - 1; i < order.size(); ++i) {
            const int32_t u = order[i];
            const auto known = static_cast<std::ptrdiff_t>(order.size());
            for (const Links& g : graphs) for (int32_t j = g.indptr[u]; j < g.indptr[u + 1]; ++j) {
                const int32_t v = g.indices[j];
                if (!seen[v]) { seen[v] = 1; order.push_back(v); }
            }
            std::sort(order.begin() + known, order.end());
        }
    }
    return order;
}

// Choose blocks for ``graphs``, which have the same vertices: as many as the size
// allows, halved until at most one edge in eight joins two of them.
inline BlockPlan plan_blocks(std::initializer_list<Links> graphs, int32_t n, ForkJoinPool& pool,
                             int32_t block_cells = BLOCK_CELLS) {
    BlockPlan plan;
    plan.n = n;
    const int most = std::min(MAX_BLOCKS, n / std::max(1, block_cells));
    if (most < 2) return plan;
    int64_t edges = 0;
    for (const Links& g : graphs) edges += static_cast<int64_t>(g.indices.size());
    auto fit = [&](BlockPlan& p) {
        for (p.blocks = most; p.blocks > 1; p.blocks /= 2) {
            std::atomic<int64_t> between{0};
            for_blocks(pool, p.blocks, [&](int b) {
                const int32_t lo = p.begin(b), hi = p.begin(b + 1);
                int64_t count = 0;
                for (int32_t i = lo; i < hi; ++i) {
                    const int32_t v = p.vertex(i);
                    for (const Links& g : graphs) for (int32_t j = g.indptr[v]; j < g.indptr[v + 1]; ++j) {
                        const int32_t to = p.where(g.indices[j]);
                        count += to < lo || to >= hi;
                    }
                }
                between.fetch_add(count, std::memory_order_relaxed);
            });
            if (between.load() * 8 <= edges) return;
        }
        p.blocks = 0;
    };
    fit(plan);
    if (plan.blocks == most) return plan;
    BlockPlan walked;
    walked.n = n;
    walked.order = walk_order(graphs, n);
    walked.place.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) walked.place[walked.order[i]] = i;
    fit(walked);
    return walked.blocks > plan.blocks ? walked : plan;
}

// The part of a graph between two places in the plan. ``outside`` marks its
// vertices that have neighbors elsewhere.
struct Part {
    std::vector<int32_t> indptr{0}, indices;
    std::vector<float> weights;

    Part(const BlockPlan& plan, int32_t lo, int32_t hi, const std::vector<int32_t>& ip, const std::vector<int32_t>& ix,
         const std::vector<float>* w = nullptr, std::vector<uint8_t>* outside = nullptr) {
        indptr.reserve(static_cast<size_t>(hi - lo) + 1);
        for (int32_t i = lo; i < hi; ++i) {
            const int32_t v = plan.vertex(i);
            for (int32_t j = ip[v]; j < ip[v + 1]; ++j) {
                const int32_t to = plan.where(ix[j]);
                if (to < lo || to >= hi) {
                    if (outside) (*outside)[i - lo] = 1;
                    continue;
                }
                indices.push_back(to - lo);
                if (w) weights.push_back((*w)[j]);
            }
            indptr.push_back(static_cast<int32_t>(indices.size()));
        }
    }
};

inline std::vector<uint8_t> take_colors(const BlockPlan& plan, int32_t lo, int32_t hi, const std::vector<uint8_t>& colors) {
    std::vector<uint8_t> part(static_cast<size_t>(hi - lo));
    for (int32_t i = lo; i < hi; ++i) part[i - lo] = colors[plan.vertex(i)];
    return part;
}

inline void put_colors(const BlockPlan& plan, int32_t lo, const std::vector<uint8_t>& part, std::vector<uint8_t>& colors) {
    for (size_t i = 0; i < part.size(); ++i) colors[plan.vertex(lo + static_cast<int32_t>(i))] = part[i];
}

// The number of edges with one color at both ends.
inline int64_t count_conflicts(const BlockPlan& plan, const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
                               const std::vector<uint8_t>& colors, ForkJoinPool& pool) {
    std::atomic<int64_t> total{0};
    for_blocks(pool, plan.blocks, [&](int b) {
        int64_t count = 0;
        for (int32_t u = plan.begin(b); u < plan.begin(b + 1); ++u)
            for (int32_t j = indptr[u]; j < indptr[u + 1]; ++j) count += colors[indices[j]] == colors[u];
        total.fetch_add(count, std::memory_order_relaxed);
    });
    return total.load() / 2;
}

// The cheapest way to rename colors 0..k-1, where cost[c * k + d] is the price of
// calling c d. Best renaming of the first few colors, for every set of names they can take.
inline std::vector<uint8_t> cheapest_names(const std::vector<int64_t>& cost, int k) {
    const uint32_t sets = uint32_t{1} << k;
    std::vector<int64_t> best(sets, std::numeric_limits<int64_t>::max());
    std::vector<uint8_t> last(sets, 0), names(static_cast<size_t>(k));
    best[0] = 0;
    for (uint32_t set = 0; set + 1 < sets; ++set) {
        int c = 0;
        for (uint32_t left = set; left; left &= left - 1) ++c;
        for (int d = 0; d < k; ++d) {
            const uint32_t with = set | uint32_t{1} << d;
            const int64_t price = best[set] + cost[static_cast<size_t>(c * k + d)];
            if (with != set && price < best[with]) { best[with] = price; last[with] = static_cast<uint8_t>(d); }
        }
    }
    uint32_t set = sets - 1;
    for (int c = k; c-- > 0; set &= ~(uint32_t{1} << names[c])) names[c] = last[set];
    return names;
}

// Swap the names of colors 1..k within blocks, so that few edges between blocks
// clash. Cells in a regular pattern leave no other way to join two blocks.
inline void match_blocks(const BlockPlan& plan, const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
                         int k, std::vector<uint8_t>& colors, ForkJoinPool& pool) {
    if (k < 2 || k > 10) return;
    const size_t K = static_cast<size_t>(k);
    // shared[b][(a * K + c) * K + d]: edges from color c in an earlier block a to color d in b.
    std::vector<std::vector<int64_t>> shared(static_cast<size_t>(plan.blocks));
    for_blocks(pool, plan.blocks, [&](int b) {
        const int32_t lo = plan.begin(b), hi = plan.begin(b + 1);
        std::vector<int64_t> count(static_cast<size_t>(b) * K * K, 0);
        for (int32_t i = lo; i < hi; ++i) {
            const int32_t v = plan.vertex(i);
            for (int32_t j = indptr[v]; j < indptr[v + 1]; ++j) {
                const int32_t to = plan.where(indices[j]);
                if (to < lo) ++count[(static_cast<size_t>(plan.block(to)) * K + colors[indices[j]] - 1) * K + colors[v] - 1];
            }
        }
        shared[b] = std::move(count);
    });
    std::vector<std::vector<uint8_t>> names;
    for (int b = 0; b < plan.blocks; ++b) {
        std::vector<int64_t> cost(K * K, 0);
        for (size_t a = 0; a < static_cast<size_t>(b); ++a)
            for (size_t c = 0; c < K; ++c) for (size_t d = 0; d < K; ++d)
                cost[d * K + names[a][c]] += shared[b][(a * K + c) * K + d];
        names.push_back(cheapest_names(cost, k));
    }
    for_blocks(pool, plan.blocks, [&](int b) {
        for (int32_t i = plan.begin(b); i < plan.begin(b + 1); ++i) {
            uint8_t& c = colors[plan.vertex(i)];
            c = static_cast<uint8_t>(names[b][c - 1] + 1);
        }
    });
}

// Recolor what clashes between blocks that are each colored in 1..used, with 1..k.
// False, with ``colors`` incomplete, if the blocks do not go together.
inline bool join_blocks(const BlockPlan& plan, const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
                        int used, int k, std::vector<uint8_t>& colors, ForkJoinPool& pool) {
    match_blocks(plan, indptr, indices, used, colors, pool);
    // The shifted blocks settle nearly everything. Now and then a search reaches the
    // end of its block and clashes with the next one, which is then in the middle
    // of a block of the other kind.
    int64_t clashes = count_conflicts(plan, indptr, indices, colors, pool);
    for (bool shifted = true; clashes > 0; shifted = !shifted) {
        for_blocks(pool, plan.blocks + shifted, [&](int b) {
            const int32_t lo = shifted ? plan.middle(b) : plan.begin(b);
            const int32_t hi = shifted ? plan.middle(b + 1) : plan.begin(b + 1);
            const Part part(plan, lo, hi, indptr, indices);
            std::vector<uint8_t> found = take_colors(plan, lo, hi, colors);
            if (!has_conflict_csr(part.indptr.data(), part.indices.data(), hi - lo, found.data())) return;
            WorkBudget work{2 * WORK_PER_MS + 5 * evict_pass_work(hi - lo, k, static_cast<int64_t>(part.indices.size()))};
            if (evict_search(part.indptr.data(), part.indices.data(), hi - lo, k, found, 1, work))
                put_colors(plan, lo, found, colors);
        });
        const int64_t left = count_conflicts(plan, indptr, indices, colors, pool);
        if (left * 2 > clashes) return false;
        clashes = left;
    }
    return true;
}

// pick_coloring() for a graph cut into blocks. Returns 0 if the blocks could not
// be joined, and the graph is to be colored whole.
inline int pick_coloring_in_blocks(const BlockPlan& plan, int n_colors, int max_depth, int rand_period,
                                   const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices,
                                   std::vector<uint8_t>& colors, ForkJoinPool& pool) {
    colors.assign(static_cast<size_t>(plan.n), 0);
    std::vector<int> used(static_cast<size_t>(plan.blocks), 0);
    for_blocks(pool, plan.blocks, [&](int b) {
        const int32_t lo = plan.begin(b), hi = plan.begin(b + 1);
        const Part part(plan, lo, hi, indptr, indices);
        std::vector<int32_t> src, dst;
        for (int32_t u = 0; u < hi - lo; ++u)
            for (int32_t j = part.indptr[u]; j < part.indptr[u + 1]; ++j)
                if (part.indices[j] > u) { src.push_back(u); dst.push_back(part.indices[j]); }
        std::vector<uint8_t> found;
        int conflicts = 0;
        used[b] = pick_coloring(hi - lo, static_cast<int32_t>(src.size()), n_colors, max_depth, rand_period,
                                /*color_mode=*/0, nullptr, nullptr, 0, part.indptr, part.indices, src, dst,
                                found, conflicts, pool);
        put_colors(plan, lo, found, colors);
    });
    const int most = *std::max_element(used.begin(), used.end());
    if (!join_blocks(plan, indptr, indices, most, std::max(n_colors, most), colors, pool)) return 0;
    return densify_colors(colors, plan.n);
}

// add_corners() for all rows, some at a time on each thread.
inline bool add_corners_in_blocks(const BlockPlan& plan,
        const std::vector<int32_t>& hard_indptr, const std::vector<int32_t>& hard_indices,
        const std::vector<int32_t>& soft_indptr, const std::vector<int32_t>& soft_indices,
        const std::vector<uint8_t>& colors, std::vector<int32_t>& ip, std::vector<int32_t>& ix, ForkJoinPool& pool) {
    struct Rows { std::vector<int32_t> ip, ix; };
    std::vector<Rows> rows(static_cast<size_t>(plan.blocks));
    std::atomic<bool> clash{false};
    std::atomic<int> next{0};
    pool.parallel([&]() {
        std::vector<int32_t> mark;
        for (int b; (b = next.fetch_add(1, std::memory_order_relaxed)) < plan.blocks;) {
            if (mark.empty()) mark.assign(static_cast<size_t>(plan.n), -1);
            if (add_corners(plan.begin(b), plan.begin(b + 1), hard_indptr, hard_indices, soft_indptr, soft_indices,
                            colors, rows[b].ip, rows[b].ix, mark)) clash.store(true, std::memory_order_relaxed);
        }
    });
    std::vector<size_t> start(1, 0);
    for (const Rows& r : rows) start.push_back(start.back() + r.ix.size());
    ip.assign(static_cast<size_t>(plan.n) + 1, 0);
    ix.resize(start.back());
    for_blocks(pool, plan.blocks, [&](int b) {
        const Rows& r = rows[b];
        for (size_t i = 0; i < r.ip.size(); ++i)
            ip[static_cast<size_t>(plan.begin(b)) + i + 1] = static_cast<int32_t>(start[b]) + r.ip[i];
        std::copy(r.ix.begin(), r.ix.end(), ix.begin() + static_cast<std::ptrdiff_t>(start[b]));
    });
    return clash.load();
}

// settle_soft_edges() for a graph cut into blocks.
inline double settle_soft_edges_in_blocks(const BlockPlan& plan, std::vector<uint8_t>& colors,
        const std::vector<int32_t>& hard_indptr, const std::vector<int32_t>& hard_indices,
        const std::vector<int32_t>& soft_indptr, const std::vector<int32_t>& soft_indices,
        const std::vector<float>& soft_weights, int n_colors, ForkJoinPool& pool) {
    // Corners first, as in settle_soft_edges(). One block that cannot keep them
    // apart is enough to give that up. Blocks that can, but do not go together,
    // leave it to a search of the whole graph.
    std::vector<int32_t> ip, ix;
    bool apart = !add_corners_in_blocks(plan, hard_indptr, hard_indices, soft_indptr, soft_indices, colors, ip, ix, pool);
    if (!apart) {
        std::vector<uint8_t> separate(static_cast<size_t>(plan.n), 0);
        std::atomic<bool> failed{false};
        for_blocks(pool, plan.blocks, [&](int b) {
            if (failed.load(std::memory_order_relaxed)) return;
            const int32_t lo = plan.begin(b), n = plan.begin(b + 1) - lo;
            const Part part(plan, lo, lo + n, ip, ix);
            const SmallestLast last(part.indptr.data(), part.indices.data(), n);
            std::vector<uint8_t> found;
            if (search_coloring(part.indptr.data(), part.indices.data(), n, n_colors, last, corner_work(n), pool,
                                /*parallel=*/false, found))
                put_colors(plan, lo, found, separate);
            else
                failed.store(true, std::memory_order_relaxed);
        });
        if (!failed.load()) {
            apart = join_blocks(plan, ip, ix, n_colors, n_colors, separate, pool);
            if (apart) colors.swap(separate);
            else apart = search_coloring(ip.data(), ix.data(), plan.n, n_colors, SmallestLast(ip.data(), ix.data(), plan.n),
                                         corner_work(plan.n), pool, /*parallel=*/true, colors);
        }
    }

    // Then the search, which leaves vertices with neighbors outside their block
    // alone. The shifted blocks take care of those.
    const std::vector<int32_t>& indptr = apart ? ip : hard_indptr;
    const std::vector<int32_t>& indices = apart ? ix : hard_indices;
    auto improve = [&](int32_t lo, int32_t hi) {
        std::vector<uint8_t> fixed(static_cast<size_t>(hi - lo), 0);
        const Part hard(plan, lo, hi, indptr, indices, nullptr, &fixed);
        const Part soft(plan, lo, hi, soft_indptr, soft_indices, &soft_weights, &fixed);
        std::vector<uint8_t> found = take_colors(plan, lo, hi, colors);
        soft_local_search(found.data(), hi - lo, hard.indptr.data(), hard.indices.data(), soft.indptr.data(),
                          soft.indices.data(), soft.weights.data(), n_colors, fixed.data());
        put_colors(plan, lo, found, colors);
    };
    for_blocks(pool, plan.blocks, [&](int b) { improve(plan.begin(b), plan.begin(b + 1)); });
    for_blocks(pool, plan.blocks + 1, [&](int b) { improve(plan.middle(b), plan.middle(b + 1)); });
    return static_cast<double>(count_conflicts(plan, soft_indptr, soft_indices, colors, pool));
}

}  // namespace ncolor_cpp

#endif  // NCOLOR_BLOCKS_HPP
