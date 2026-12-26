/*
 * label_runs.hpp: number labels 1..N, and give their separate pieces numbers too.
 *
 * A row of the last axis is a list of runs, stretches of one label. An image of
 * cells has far fewer runs than pixels, so the image is read once to list the
 * runs, and the rest works on the list: which labels there are, which runs
 * belong together, and what number each gets. Two runs belong together when
 * they have the same label and touch, corners included.
 *
 * Nearly every label is in one piece, and that takes no joining to see. If all
 * runs of a label but the first touch, or lead to, a run that comes before them
 * in the image, then each leads on to the first one. So each run looks one
 * step back along every axis, the few that find nothing look a little further,
 * and only the runs of a label with one that still found nothing get joined.
 */

#ifndef NCOLOR_LABEL_RUNS_HPP
#define NCOLOR_LABEL_RUNS_HPP

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "dispatch.hpp"
#include "intrinsics.hpp"

namespace ncolor_cpp {

class LabelRuns {
public:
    LabelRuns(int32_t* labels, const std::vector<int64_t>& shape, ForkJoinPool& pool, int n_threads)
        : labels_(labels), pool_(pool) {
        for (int64_t extent : shape) {
            total_ *= extent;
            if (extent != 1) lead_.push_back(extent);
        }
        if (!lead_.empty()) {
            width_ = lead_.back();
            lead_.pop_back();
        }
        if (width_ > std::numeric_limits<int32_t>::max())
            throw std::overflow_error("the last axis of the image is too long");
        rows_ = total_ ? total_ / width_ : 0;
        const int64_t bands = n_threads <= 1 || total_ < 32768 ? 1 : 4 * static_cast<int64_t>(n_threads);
        band_rows_ = std::max<int64_t>(1, (rows_ + bands - 1) / bands);
        bands_.resize(static_cast<size_t>((rows_ + band_rows_ - 1) / band_rows_));
    }

    // List the runs. ``prepare(begin, end)`` is called for each range of pixels
    // just before it is read, so it can fill that part of the image.
    template <typename F>
    void find(F prepare) {
        first_run_.resize(static_cast<size_t>(rows_) + 1);
        const int64_t some = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, width_));
        each_band_([&](Band& band, int64_t begin, int64_t end) {
            band.runs.clear();
            band.row.resize(static_cast<size_t>(width_));
            band.low = band.high = 0;
            for (int64_t row = begin; row < end; row += some) {
                const int64_t stop = std::min(end, row + some);
                prepare(row * width_, stop * width_);
                for (int64_t r = row; r < stop; ++r) find_in_row_(band, r);
            }
            for (const Run& run : band.runs) {
                band.low = std::min(band.low, run.label);
                band.high = std::max(band.high, run.label);
            }
        });
        n_runs_ = 0;
        low_ = high_ = 0;
        for (Band& band : bands_) {
            band.first = n_runs_;
            n_runs_ += static_cast<int64_t>(band.runs.size());
            low_ = std::min(low_, band.low);
            high_ = std::max(high_, band.high);
        }
        first_run_[rows_] = n_runs_;
        if (bands_.size() > 1) each_band_([&](Band& band, int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) first_run_[row] += band.first;
        });
    }
    void find() { find([](int64_t, int64_t) {}); }

    // The smallest and largest label, or 0 if that is smaller or larger.
    int32_t low() const { return low_; }
    int32_t high() const { return high_; }

    // Renumber positive labels to 1..N in ascending order, or in the order they
    // appear. Returns N. The image itself changes with write().
    int32_t compact(bool first_seen) {
        std::vector<int32_t> known;      // the labels in order, when they are too spread out for a table
        const bool table = high_ <= std::max<int64_t>(4096, 4 * total_);
        if (!table) {
            for (const Band& band : bands_) for (const Run& run : band.runs) known.push_back(run.label);
            std::sort(known.begin(), known.end());
            known.erase(std::unique(known.begin(), known.end()), known.end());
        }
        const int64_t size = (table ? static_cast<int64_t>(high_) : static_cast<int64_t>(known.size())) + 1;
        auto place = [&](int32_t label) {
            return table ? label : static_cast<int32_t>(std::lower_bound(known.begin(), known.end(), label) - known.begin()) + 1;
        };
        std::vector<int32_t> number(static_cast<size_t>(size), 0);
        int32_t n = 0;
        if (first_seen) {
            for (const Band& band : bands_) for (const Run& run : band.runs) {
                int32_t& to = number[place(run.label)];
                if (!to) to = ++n;
            }
        } else {
            if (table) mark_(number);
            else std::fill(number.begin() + 1, number.end(), 1);
            for (int32_t& to : number) if (to) to = ++n;
        }
        bool same = table;
        for (int64_t i = 1; same && i < size; ++i) same = number[i] == i;
        if (same) return n;
        each_band_([&](Band& band, int64_t, int64_t) {
            for (Run& run : band.runs) run.label = number[place(run.label)];
        });
        changed_ = true;
        high_ = n;
        return n;
    }

    // Make separate pieces of a label into labels of their own. The first piece
    // of each label in the image keeps the label, and the others are numbered
    // after ``n_labels`` in scan order. Returns the largest number. ``values``
    // holds something per label, entry 0 for background, and gets an entry for
    // each new piece. ``wrap`` joins pieces across opposite edges.
    int32_t split(int32_t n_labels, bool wrap, std::vector<int64_t>* values = nullptr) {
        if (n_runs_ > std::numeric_limits<int32_t>::max())
            throw std::overflow_error("label: too many separate pieces; pass split=False");
        wrap_ = wrap;
        std::unique_ptr<std::atomic<uint8_t>[]> open(new std::atomic<uint8_t>[static_cast<size_t>(n_labels) + 1]);
        if (!find_open_labels_(n_labels, open.get())) return n_labels;
        joined_.reset(new std::atomic<int32_t>[static_cast<size_t>(n_runs_)]);
        each_band_([&](Band& band, int64_t, int64_t) {
            band.open.clear();
            for (size_t i = 0; i < band.runs.size(); ++i) {
                if (!open[band.runs[i].label].load(std::memory_order_relaxed)) continue;
                const int64_t at = band.first + static_cast<int64_t>(i);
                band.open.push_back(static_cast<int32_t>(at));
                set_(at, static_cast<int32_t>(at));
            }
        });
        const std::vector<Steps> earlier = rows_around_(true);
        each_band_([&](Band& band, int64_t begin, int64_t) { join_runs_(band, begin, earlier, open.get()); });
        // Number the pieces at their first runs, and let the others look theirs up.
        each_band_([&](Band& band, int64_t, int64_t) {
            band.firsts.clear();
            for (int32_t at : band.open) if (get_(at) == at) band.firsts.push_back(at);
        });
        std::vector<uint8_t> found(static_cast<size_t>(n_labels) + 1, 0);
        int32_t n = n_labels;
        for (const Band& band : bands_) for (int32_t at : band.firsts) {
            const int32_t label = band.runs[static_cast<size_t>(at - band.first)].label;
            if (found[label] && n == std::numeric_limits<int32_t>::max())
                throw std::overflow_error("label: too many separate pieces; pass split=False");
            set_(at, ~(found[label] ? ++n : label));
            if (found[label] && values) values->push_back((*values)[label]);
            found[label] = 1;
        }
        if (n == n_labels) return n;
        each_band_([&](Band& band, int64_t, int64_t) {
            for (int32_t at : band.open) {
                int32_t to = get_(at);
                while (to >= 0) to = get_(to);
                band.runs[static_cast<size_t>(at - band.first)].label = ~to;
            }
        });
        changed_ = true;
        high_ = n;
        return n;
    }

    // Put the new numbers in the image.
    void write() {
        if (changed_) each_band_([&](Band& band, int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                int32_t* at = labels_ + row * width_;
                for (int64_t i = first_run_[row] - band.first; i < first_run_[row + 1] - band.first; ++i) {
                    const Run& run = band.runs[static_cast<size_t>(i)];
                    for (int32_t x = run.begin; x < run.end; ++x) at[x] = run.label;
                }
            }
        });
        changed_ = false;
    }

private:
    struct Run { int32_t begin, end, label; };
    struct Start { int64_t row; int32_t run; };     // a run, counted from the band's first
    struct Band {                       // some rows
        std::vector<Run> runs;
        std::vector<Run> row;           // room to list the runs of one row
        int64_t first = 0;              // number of its first run
        int32_t low = 0, high = 0;
        std::vector<Start> starts;      // runs that touch none before them
        std::vector<int32_t> open;      // runs of labels that may be in pieces
        std::vector<int32_t> firsts;    // those that come first in their piece
    };
    static constexpr int64_t BLOCK = 64;
    static constexpr int64_t WALK = 12;     // rows
    static constexpr size_t SEARCH = 64;    // runs
    using Steps = std::vector<int>;     // from one row to another, along the leading axes

    template <typename F>
    void each_band_(F work) {
        auto some = [&](size_t begin, size_t end) {
            for (size_t b = begin; b < end; ++b) {
                const int64_t row = static_cast<int64_t>(b) * band_rows_;
                work(bands_[b], row, std::min(rows_, row + band_rows_));
            }
        };
        if (bands_.size() <= 1) some(0, bands_.size());
        else dispatch_parallel(pool_, bands_.size(), bands_.size(), some);
    }

    // Mark where the label changes, and visit only those places. Each ends a
    // run, which is kept if it has a label.
    void find_in_row_(Band& band, int64_t row) {
        first_run_[row] = static_cast<int64_t>(band.runs.size());
        const int32_t* at = labels_ + row * width_;
        uint8_t changes[BLOCK];
        Run* const found = band.row.data();
        int32_t n = 0, start = 0;
        auto end_run = [&](int32_t end) {
            found[n] = {start, end, at[start]};
            n += at[start] != 0;
            start = end;
        };
        for (int64_t x = 1; x < width_; x += BLOCK) {
            const int64_t size = std::min(BLOCK, width_ - x);
            const int32_t label = at[start];
            int32_t other = 0;
            for (int64_t i = 0; i < size; ++i) other |= at[x + i] ^ label;
            if (!other) continue;
            for (int64_t i = 0; i < size; ++i) changes[i] = at[x + i] != at[x + i - 1];
            for_each_flag(changes, static_cast<size_t>(size), [&](size_t i) { end_run(static_cast<int32_t>(x + static_cast<int64_t>(i))); });
        }
        end_run(static_cast<int32_t>(width_));
        band.runs.insert(band.runs.end(), found, found + n);
    }

    // Set number[label] to 1 for every label present.
    void mark_(std::vector<int32_t>& number) {
        const size_t size = number.size();
        if (bands_.size() <= 1 || size * bands_.size() > static_cast<size_t>(total_) / 4) {
            for (const Band& band : bands_) for (const Run& run : band.runs) number[run.label] = 1;
            return;
        }
        std::vector<uint8_t> seen(size * bands_.size(), 0);
        each_band_([&](Band& band, int64_t, int64_t) {
            uint8_t* own = seen.data() + size * static_cast<size_t>(&band - bands_.data());
            for (const Run& run : band.runs) own[run.label] = 1;
        });
        for (size_t b = 0; b < bands_.size(); ++b)
            for (size_t label = 0; label < size; ++label) number[label] |= seen[b * size + label];
    }

    // The rows around a row, or only the half that comes before it, which is
    // enough to see every pair of rows once.
    std::vector<Steps> rows_around_(bool before) const {
        const size_t axes = lead_.size();
        int64_t count = 1;
        for (size_t d = 0; d < axes; ++d) count *= 3;
        std::vector<Steps> found;
        for (int64_t code = 0; code < (before ? count / 2 : count); ++code) {
            if (code == count / 2) continue;        // the row itself
            Steps steps(axes);
            int64_t rest = code;
            for (size_t d = axes; d-- > 0; rest /= 3) steps[d] = static_cast<int>(rest % 3) - 1;
            found.push_back(steps);
        }
        return found;
    }

    // Look for labels that may be in several pieces. Labels are compared in the
    // image, where they may still have their old numbers.
    bool find_open_labels_(int32_t n_labels, std::atomic<uint8_t>* open) {
        std::vector<int64_t> stride(lead_.size(), 1);
        for (size_t d = lead_.size(); d-- > 1;) stride[d - 1] = stride[d] * lead_[d];
        each_band_([&](Band& band, int64_t begin, int64_t end) {
            band.starts.clear();
            std::vector<int64_t> back;      // how far back the rows before are
            const Run* run = band.runs.data();
            for (int64_t row = begin; row < end; ++row) {
                back.clear();
                for (size_t d = lead_.size(); d-- > 0;)
                    if (row / stride[d] % lead_[d] > 0) back.push_back(stride[d] * width_);
                const int32_t* const at = labels_ + row * width_;
                for (const Run* const last = run + (first_run_[row + 1] - first_run_[row]); run != last; ++run) {
                    const int32_t label = at[run->begin];
                    // Try three pixels before the whole run.
                    const int32_t *a = at + run->begin, *b = at + run->end - 1, *c = a + (b - a) / 2;
                    int touches = 0;
                    for (int64_t to : back) touches |= (a[-to] == label) | (b[-to] == label) | (c[-to] == label);
                    for (size_t i = 0; !touches && i < back.size(); ++i)
                        touches = seek_(at - back[i], run->begin, run->end, label) >= 0;
                    if (!touches) band.starts.push_back({row, static_cast<int32_t>(run - band.runs.data())});
                }
            }
        });
        // The first start of a label is where it begins. Any other has to lead
        // to a run before it.
        for (int32_t label = 0; label <= n_labels; ++label) open[label].store(0, std::memory_order_relaxed);
        std::vector<uint8_t> begun(static_cast<size_t>(n_labels) + 1, 0);
        for (Band& band : bands_) {
            size_t kept = 0;
            for (const Start& start : band.starts) {
                uint8_t& seen = begun[band.runs[static_cast<size_t>(start.run)].label];
                if (seen) band.starts[kept++] = start;
                seen = 1;
            }
            band.starts.resize(kept);
        }
        const std::vector<Steps> around = rows_around_(false);
        std::atomic<bool> any{false};
        each_band_([&](Band& band, int64_t, int64_t) {
            std::vector<int64_t> at, seen;
            for (const Start& start : band.starts) {
                const Run& run = band.runs[static_cast<size_t>(start.run)];
                if (open[run.label].load(std::memory_order_relaxed) || walk_back_(start.row, run, stride)
                    || search_back_(band.first + start.run, start.row, around, at, seen)) continue;
                open[run.label].store(1, std::memory_order_relaxed);
                any.store(true, std::memory_order_relaxed);
            }
        });
        return any.load();
    }

    // The first pixel of a label in a row that touches pixels begin to end of
    // the row next to it, or -1.
    int64_t seek_(const int32_t* at, int64_t begin, int64_t end, int32_t label) const {
        const int64_t stop = std::min(end + 1, width_);
        for (int64_t x = std::max<int64_t>(begin - 1, 0); x < stop; ++x) if (at[x] == label) return x;
        return -1;
    }

    // Part of the run around pixel x. Following all of a very long run from
    // every place that meets it could take forever.
    struct Span { int64_t begin, end; };
    Span span_(const int32_t* at, int64_t x) const {
        const int64_t low = std::max<int64_t>(0, x - BLOCK), high = std::min(width_, x + BLOCK);
        Span span{x, x + 1};
        while (span.begin > low && at[span.begin - 1] == at[x]) --span.begin;
        while (span.end < high && at[span.end] == at[x]) ++span.end;
        return span;
    }

    // Whether a short walk forward from a run along one axis meets a run before
    // it, one step back along an earlier axis. This is what happens where a new
    // slice of a cell begins outside the slice before.
    bool walk_back_(int64_t row, const Run& run, const std::vector<int64_t>& stride) const {
        const int32_t label = labels_[row * width_ + run.begin];
        for (size_t d = lead_.size(); d-- > 1;) {
            const int64_t place = row / stride[d] % lead_[d];
            Span span{run.begin, run.end};
            for (int64_t k = 1; k <= WALK && place + k < lead_[d]; ++k) {
                const int32_t* const at = labels_ + (row + k * stride[d]) * width_;
                const int64_t x = seek_(at, span.begin, span.end, label);
                if (x < 0) break;
                span = span_(at, x);
                for (size_t e = 0; e < d; ++e)
                    if (row / stride[e] % lead_[e] > 0 && seek_(at - stride[e] * width_, span.begin, span.end, label) >= 0) return true;
            }
        }
        return false;
    }

    // Whether a run is connected to one before it through a few others. False
    // only means that there may be more to see.
    bool search_back_(int64_t start, int64_t row, const std::vector<Steps>& around, std::vector<int64_t>& at, std::vector<int64_t>& seen) const {
        seen.assign({start, row});      // pairs of a run and its row
        size_t looks = 0;
        for (size_t i = 0; i < seen.size() && i < 2 * SEARCH; i += 2) {
            const Run& run = runs_of_(seen[i + 1])[seen[i] - first_run_[seen[i + 1]]];
            place_(seen[i + 1], at);
            for (const Steps& steps : around) {
                const int64_t other = step_(at, steps, false);
                if (other < 0) continue;
                const Run* const others = runs_of_(other);
                const Run* const end = others + (first_run_[other + 1] - first_run_[other]);
                const Run* to = std::lower_bound(others, end, run.begin, [](const Run& a, int32_t x) { return a.end < x; });
                for (; to != end && to->begin <= run.end && seen.size() < 4 * SEARCH; ++to) {
                    if (++looks > 32 * SEARCH) return false;
                    if (to->label != run.label) continue;
                    const int64_t found = first_run_[other] + (to - others);
                    if (found < start) return true;
                    bool known = false;
                    for (size_t j = 0; j < seen.size(); j += 2) known |= seen[j] == found;
                    if (!known) { seen.push_back(found); seen.push_back(other); }
                }
            }
        }
        return false;
    }

    // Where a row is along the leading axes, and the row some steps away from
    // there, or -1 if it is outside.
    void place_(int64_t row, std::vector<int64_t>& at) const {
        at.resize(lead_.size());
        for (size_t d = lead_.size(); d-- > 0; row /= lead_[d]) at[d] = row % lead_[d];
    }
    int64_t step_(const std::vector<int64_t>& at, const Steps& steps, bool wrap) const {
        int64_t row = 0;
        for (size_t d = 0; d < lead_.size(); ++d) {
            int64_t to = at[d] + steps[d];
            if (to < 0 || to >= lead_[d]) {
                if (!wrap) return -1;
                to = to < 0 ? to + lead_[d] : to - lead_[d];
            }
            row = row * lead_[d] + to;
        }
        return row;
    }

    // Join the runs of open labels to the rows before.
    void join_runs_(const Band& band, int64_t row, const std::vector<Steps>& earlier, const std::atomic<uint8_t>* open) {
        std::vector<int64_t> at;
        for (auto next = band.open.begin(); next != band.open.end();) {
            while (first_run_[row + 1] <= *next) ++row;
            const auto mine = next;
            while (next != band.open.end() && *next < first_run_[row + 1]) ++next;
            place_(row, at);
            if (wrap_) join_ends_(row, row, open);
            for (const Steps& steps : earlier) {
                const int64_t other = step_(at, steps, wrap_);
                if (other < 0) continue;
                // Both rows are in order, so go through them together.
                const Run* const others = runs_of_(other);
                const Run* const others_end = others + (first_run_[other + 1] - first_run_[other]);
                const Run* from = others;
                for (auto i = mine; i != next; ++i) {
                    const Run& run = band.runs[static_cast<size_t>(*i - band.first)];
                    while (from != others_end && from->end < run.begin) ++from;
                    for (const Run* to = from; to != others_end && to->begin <= run.end; ++to)
                        if (to->label == run.label) join_(*i, first_run_[other] + (to - others));
                }
                if (wrap_) { join_ends_(row, other, open); join_ends_(other, row, open); }
            }
        }
    }

    const Run* runs_of_(int64_t row) const {
        const Band& band = bands_[static_cast<size_t>(row / band_rows_)];
        return band.runs.data() + (first_run_[row] - band.first);
    }

    // On a torus the last pixel of a row touches the first of the other.
    void join_ends_(int64_t row, int64_t other, const std::atomic<uint8_t>* open) {
        const int64_t last = first_run_[row + 1] - 1, first = first_run_[other];
        if (last < first_run_[row] || first == first_run_[other + 1]) return;
        const Run& a = runs_of_(row)[last - first_run_[row]];
        const Run& b = *runs_of_(other);
        if (a.end == width_ && b.begin == 0 && a.label == b.label && open[a.label].load(std::memory_order_relaxed)) join_(last, first);
    }

    // Sets of runs, joined by several threads at once. The earliest run of a
    // set ends up representing it, whatever the order of the joins.
    int32_t get_(int64_t run) const { return joined_[run].load(std::memory_order_relaxed); }
    void set_(int64_t run, int32_t to) { joined_[run].store(to, std::memory_order_relaxed); }
    int32_t find_(int64_t run) {
        int32_t at = static_cast<int32_t>(run);
        for (int32_t to = get_(at); to != at; to = get_(at)) {
            const int32_t next = get_(to);
            if (next != to) set_(at, next);
            at = next;
        }
        return at;
    }
    void join_(int64_t a, int64_t b) {
        if (get_(a) == get_(b)) return;
        for (;;) {
            int32_t late = find_(a), early = find_(b);
            if (late == early) return;
            if (late < early) std::swap(late, early);
            int32_t expected = late;
            if (joined_[late].compare_exchange_strong(expected, early, std::memory_order_relaxed)) return;
        }
    }

    int32_t* labels_;
    ForkJoinPool& pool_;
    bool wrap_ = false, changed_ = false;
    int32_t low_ = 0, high_ = 0;
    int64_t total_ = 1, width_ = 1, rows_ = 0, band_rows_ = 1, n_runs_ = 0;
    std::vector<int64_t> lead_;                        // the extents of all axes but the last
    std::vector<Band> bands_;
    std::vector<int64_t> first_run_;                   // number of each row's first run
    std::unique_ptr<std::atomic<int32_t>[]> joined_;   // an earlier run of the same piece, for runs of open labels
};

}  // namespace ncolor_cpp

#endif  // NCOLOR_LABEL_RUNS_HPP
