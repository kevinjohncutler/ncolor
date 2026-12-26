// A limit on how much a search may do, counted in work instead of time.
//
// The color searches need a limit, since proving that a graph does not fit
// in k colors can take forever. A clock is the wrong one: on a busy or slow
// machine it runs out earlier in the search, and the same graph then comes
// back with other colors, or with one color more. Counted work stops at the
// same step everywhere.
#pragma once

#include <cstdint>

namespace ncolor_cpp {

// One unit is about a nanosecond on an Apple M5, so that budgets read like
// times. Each search charges for its steps with constants fitted there.
struct WorkBudget {
    int64_t left;

    bool spent() const { return left <= 0; }
    // Charge for a step about to be taken; false when nothing is left for it.
    bool charge(int64_t units) {
        if (spent()) return false;
        left -= units;
        return true;
    }
};

constexpr int64_t WORK_PER_MS = 1'000'000;

}  // namespace ncolor_cpp
