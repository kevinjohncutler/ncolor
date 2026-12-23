/*
Fork-Join Thread Pool for parallel dispatch.

Sense-reversing centralized barrier with a wait-on-address idle path:
  * **Spin** (FORKJOIN_SPIN_PAUSES pauses, about 100 us) catches the next
    fork-join of the same call within a microsecond or two.
  * After the spin window expires, workers wait on the barrier sense
    via a kernel wait-on-address primitive:
      - macOS:  ``__ulock_wait(UL_COMPARE_AND_WAIT, ...)``
      - Linux:  ``futex(FUTEX_WAIT_PRIVATE, ...)``
      - Windows:``WaitOnAddress``
      - WebAssembly threads: ``emscripten_futex_wait`` (Atomics.wait)
    The last participant to arrive at the barrier wakes all sleeping
    workers via the matching wake primitive. Wake latency is ~µs on
    all platforms.

Why wait-on-address rather than the older ``sleep_for(5ms)`` macOS
fallback or ``yield`` Linux loop: the sleep path regressed small-job
multi-T perf 60-100× on macOS (each ``parallel()`` had to pay ~2.5 ms
mean wake delay because nanosleep below the ~10 ms scheduler tick is
clamped); the yield path caused a ``swtch_pri`` storm (~1700%% CPU
across 19 idle workers). wait-on-address gives the µs-class wake of
spin/yield AND the ~0%% idle CPU of sleep — strictly better.

Original ThreadPool: Copyright (c) 2012 Jakob Progsch, Václav Zeman (zlib license).
Rewritten by William Silversmith and Kevin Cutler, 2025-2026.
*/

#ifndef NCOLOR_THREADPOOL_H
#define NCOLOR_THREADPOOL_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <system_error>
#include <functional>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "affinity.hpp"  // optional, opt-in CPU pinning (NCOLOR_PIN_THREADS)

// ---- Platform wait-on-address primitives ---------------------------------
#if defined(__EMSCRIPTEN__)
  #include <emscripten/threading.h>
  #include <climits>
  #include <cmath>
#elif defined(__APPLE__)
  // Darwin private but ABI-stable since macOS 10.12. Used by libc's
  // os_unfair_lock and friends. xnu source defines the codes; we
  // forward-declare here.
  extern "C" {
    int __ulock_wait(uint32_t operation, void* addr, uint64_t value,
                     uint32_t timeout_us);
    int __ulock_wake(uint32_t operation, void* addr, uint64_t wake_value);
  }
  // UL_COMPARE_AND_WAIT = 1; ULF_WAKE_ALL = 0x100.
  #define FORKJOIN_UL_COMPARE_AND_WAIT 1
  #define FORKJOIN_ULF_WAKE_ALL        0x00000100
#elif defined(__linux__)
  #include <linux/futex.h>
  #include <sys/syscall.h>
  #include <unistd.h>
  #include <climits>
#elif defined(_WIN32)
  // Prevent windows.h from defining `min`/`max` macros that break
  // std::numeric_limits<>::max() etc. in downstream code.
  #ifndef NOMINMAX
  #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #pragma comment(lib, "Synchronization.lib")
#endif

namespace ncolor_threadpool_detail {

// Sleep until the value at *addr is no longer equal to ``expected``.
// Spurious wake-ups are allowed; the caller must re-check the value.
inline void wait_on_value(int* addr, int expected) {
#if defined(__EMSCRIPTEN__)
    emscripten_futex_wait(addr, static_cast<uint32_t>(expected), INFINITY);
#elif defined(__APPLE__)
    __ulock_wait(FORKJOIN_UL_COMPARE_AND_WAIT,
                  reinterpret_cast<void*>(addr),
                  static_cast<uint64_t>(static_cast<uint32_t>(expected)),
                  /*timeout_us=*/0);
#elif defined(__linux__)
    ::syscall(SYS_futex, reinterpret_cast<int*>(addr),
              FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
#elif defined(_WIN32)
    int local_expected = expected;
    WaitOnAddress(reinterpret_cast<volatile void*>(addr),
                   &local_expected, sizeof(int), INFINITE);
#else
    // Fallback: tight spin (shouldn't happen on any supported platform).
    while (*reinterpret_cast<volatile int*>(addr) == expected) {}
#endif
}

// Wake every waiter on this address.
inline void wake_all(int* addr) {
#if defined(__EMSCRIPTEN__)
    emscripten_futex_wake(addr, INT_MAX);
#elif defined(__APPLE__)
    __ulock_wake(FORKJOIN_UL_COMPARE_AND_WAIT | FORKJOIN_ULF_WAKE_ALL,
                  reinterpret_cast<void*>(addr), 0);
#elif defined(__linux__)
    ::syscall(SYS_futex, reinterpret_cast<int*>(addr),
              FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#elif defined(_WIN32)
    WakeByAddressAll(reinterpret_cast<void*>(addr));
#endif
}

}  // namespace ncolor_threadpool_detail

// Cross-platform spin-pause hint
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <immintrin.h>
  #define FORKJOIN_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(_M_ARM64)
  #ifdef _MSC_VER
    #include <intrin.h>
    #define FORKJOIN_PAUSE() __isb(_ARM64_BARRIER_SY)
  #else
    #define FORKJOIN_PAUSE() __asm__ __volatile__("isb")
  #endif
#else
  #define FORKJOIN_PAUSE() ((void)0)
#endif

// How many pauses to spin before falling back to the kernel
// wait-on-address: a window of roughly 100 us, long enough to cover the
// serial stretches between two parallel steps of one call (waking parked
// workers costs 20 to 100 us each time), short enough that genuinely idle
// pools fall through to the kernel wait (~0% CPU once parked). On arm64
// the pause is ``isb``; ``yield`` is a no-op there and the window would
// last 2 us. WebAssembly has no pause at all, only the load, so it counts
// further.
#ifndef FORKJOIN_SPIN_PAUSES
#if defined(__EMSCRIPTEN__)
#define FORKJOIN_SPIN_PAUSES 131072
#else
#define FORKJOIN_SPIN_PAUSES 8192
#endif
#endif

class ForkJoinPool {
public:
    explicit ForkJoinPool(size_t num_threads)
        : num_participants_(num_threads > 0 ? num_threads : 1),
          num_workers_(num_participants_ - 1),
          alive_(true),
          bar_count_(0),
          bar_sense_(0)
    {
        // Workers wait at a start gate before they touch the barrier.
        // If creating a thread fails partway (address space, thread
        // limits), the ones already running would otherwise be parked
        // at a barrier that can never fill, and destroying them
        // joinable during unwinding would call std::terminate: measured
        // as a core dump from a Python process that asked for a fifth
        // engine under a memory cap. With the gate, a failure tells
        // the started workers to leave, joins them, and rethrows, and
        // the caller gets an exception it can catch.
        workers_.reserve(num_workers_);
        try {
            for (size_t i = 0; i < num_workers_; ++i) {
                // Test hook: make worker N fail to start, as the OS would
                // when out of threads. Reaching this path for real means
                // exhausting the system, which Linux can be made to do
                // in milliseconds under an address-space cap and Windows
                // cannot within a test's budget (97 s on a VM, over
                // 400 s on a CI runner).
                if (i == fail_thread_at_()) {
                    throw std::system_error(
                        std::make_error_code(std::errc::resource_unavailable_try_again),
                        "ncolor: thread creation failure injected by "
                        "NCOLOR_TEST_FAIL_THREAD_AT");
                }
                workers_.emplace_back(&ForkJoinPool::worker_main_, this, i);
            }
        } catch (...) {
            start_.store(-1, std::memory_order_release);
            ncolor_threadpool_detail::wake_all(
                reinterpret_cast<int*>(&start_));
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            throw;
        }
        start_.store(1, std::memory_order_release);
        ncolor_threadpool_detail::wake_all(reinterpret_cast<int*>(&start_));
    }

    // Execute fn on all workers + calling thread, block until all complete.
    // fn must be safe to call from multiple threads concurrently.
    template <typename F>
    void parallel(F&& fn) {
        if (num_workers_ == 0) {
            fn();
            return;
        }
        work_error_ = nullptr;
        work_fn_ = [this, &fn]() {
            try {
                fn();
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex_);
                if (!work_error_) work_error_ = std::current_exception();
            }
        };
        barrier_wait_();   // release workers (they're waiting at start barrier)
        work_fn_();        // main thread participates
        barrier_wait_();   // every participant finishes, including after exceptions
        work_fn_ = {};
        if (work_error_) std::rethrow_exception(work_error_);
    }

    ~ForkJoinPool() {
        alive_.store(false, std::memory_order_relaxed);
        // Release workers from their start-barrier wait so they can see alive_==false
        barrier_wait_();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    // Non-copyable, non-movable
    ForkJoinPool(const ForkJoinPool&) = delete;
    ForkJoinPool& operator=(const ForkJoinPool&) = delete;

private:
    // Read at every pool construction, not once per process: a test
    // builds one pool that must succeed and then asks for pools that
    // must fail. Pools are constructed a handful of times per process,
    // so the lookup costs nothing.
    static size_t fail_thread_at_() {
        const char* e = std::getenv("NCOLOR_TEST_FAIL_THREAD_AT");
        if (!e || !*e) return static_cast<size_t>(-1);
        char* end = nullptr;
        const unsigned long long n = std::strtoull(e, &end, 10);
        return end != e ? static_cast<size_t>(n) : static_cast<size_t>(-1);
    }

    void worker_main_(size_t worker_index) {
        // Hold at the gate until the constructor has either created
        // every worker (1) or given up (-1). Nothing here has touched
        // the barrier yet, so a worker told to leave can simply return.
        while (start_.load(std::memory_order_acquire) == 0) {
            ncolor_threadpool_detail::wait_on_value(
                reinterpret_cast<int*>(&start_), 0);
        }
        if (start_.load(std::memory_order_acquire) < 0) return;
        // Opt-in (NCOLOR_PIN_THREADS), Linux-only; a no-op otherwise.
        ncolor::affinity::pin_worker(static_cast<unsigned>(worker_index),
                                     static_cast<unsigned>(num_workers_));
        for (;;) {
            barrier_wait_();   // wait for work to be posted
            if (!alive_.load(std::memory_order_relaxed)) return;
            work_fn_();        // execute work
            barrier_wait_();   // signal completion
        }
    }

    // Sense-reversing centralized barrier with kernel wait-on-address
    // idle path. Spin covers tight back-to-back fork-join cycles; once
    // the spin window expires, workers park in the kernel until the
    // last participant arrives and calls wake_all.
    void barrier_wait_() {
        const int local_sense = 1 - bar_sense_.load(std::memory_order_relaxed);
        const size_t arrived = bar_count_.fetch_add(1, std::memory_order_acq_rel) + 1;

        if (arrived == num_participants_) {
            // Last to arrive: reset count, flip sense, wake any sleepers.
            // wake_all is cheap when no one is waiting (just a syscall
            // that returns immediately); cheap enough to call
            // unconditionally rather than tracking a "someone is parked"
            // flag.
            bar_count_.store(0, std::memory_order_relaxed);
            bar_sense_.store(local_sense, std::memory_order_release);
            ncolor_threadpool_detail::wake_all(
                reinterpret_cast<int*>(&bar_sense_));
            return;
        }

        // Phase 1: spin. Covers tight back-to-back fork-join cycles.
        for (int i = 0; i < FORKJOIN_SPIN_PAUSES; ++i) {
            if (bar_sense_.load(std::memory_order_acquire) == local_sense) {
                return;
            }
            FORKJOIN_PAUSE();
        }

        // Phase 2: park in the kernel until the sense flips. Spurious
        // wake-ups are possible (wait returns "earlier than expected"
        // is documented behavior on every platform), so re-check in a
        // loop. The wait primitive does its own compare-then-park
        // atomically, so it's race-free: if the sense already flipped
        // after the spin loop, wait returns immediately (EAGAIN /
        // ERROR_TIMEOUT-equivalent), and we exit on the next load.
        while (bar_sense_.load(std::memory_order_acquire) != local_sense) {
            // Wait while sense is still the OLD value (1 - local_sense).
            ncolor_threadpool_detail::wait_on_value(
                reinterpret_cast<int*>(&bar_sense_),
                1 - local_sense);
        }
    }

    const size_t num_participants_;  // workers + 1 (main thread)
    const size_t num_workers_;
    std::atomic<bool> alive_;

    // Barrier state
    std::atomic<size_t> bar_count_;
    std::atomic<int> bar_sense_;
    std::atomic<int> start_{0};      // 0 hold, 1 go, -1 leave

    // Current work function (set by parallel(), read by workers)
    std::function<void()> work_fn_;
    std::exception_ptr work_error_;
    std::mutex error_mutex_;

    std::vector<std::thread> workers_;
};

#endif // NCOLOR_THREADPOOL_H
