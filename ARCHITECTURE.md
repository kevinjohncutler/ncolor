# ncolor architecture

Developer notes on the C++ engine, kernel layout, and runtime
machinery. End-users don't need any of this — `pip install ncolor`
gives you a precompiled wheel and the public API in
[README.md](README.md) is the whole story. This document is for
contributors and anyone debugging an editable / NAS-mounted install.

## C++ engine

All logic lives in the headers under `cpp/`, and `engine.hpp` holds the
classes that run it: option defaults, input checks, and the pipeline.
Python (`cpp/binding.cpp`), C (`cpp/ncolor_c.cpp`), and JavaScript
(`js/ncolor.mjs`, over the C interface compiled to WebAssembly) only
convert arguments and results.

WebGPU is the one exception. C++ does not compile to WGSL, so
`js/gpu.mjs` implements the per-pixel stages a second time: the exact
distance fill, the bridge and stub cleanup, and the pair search. Graph
work stays in the engine, reached through `Solver::color_contacts`. The
pair order cannot affect the result, since the engine sorts pairs, so the
GPU path returns the colors `label` does.

The Python package builds the single extension `ncolor._backend._impl`.
The engine owns a persistent thread pool and runs

```
split → expand → find_pairs → color → soft post-pass → apply_lut
```

end-to-end under one `gil_scoped_release`.

`split` numbers the separate pieces of each label, so that every vertex
of the graph is one connected cell and a 2D graph of touching cells is
planar. Calls that refer to cells by label skip it.

`Solver.color_graph` enters that pipeline at the `color` stage: it takes
an edge list instead of an image, so expand / find_pairs / apply_lut are
skipped and the picker plus the soft post-pass run unchanged. That is
what lets the vector front end (`ncolor.geo.label`, adjacency from
Shapely rather than a pixel walk) reuse the engine as-is.

The C++ engine auto-calibrates its thread count once per machine
(~50–300 ms hidden under the user's first `import ncolor`) and caches
the result. Skip calibration with `NCOLOR_NO_CALIBRATE=1` (CI /
cross-compile builds).

The package holds two engine objects for the life of the process, a
`Solver` (label / connect / color_graph) and an `ExpandEngine`
(expand_labels / format_labels), created on first use in
`ncolor._engines`. Engines that resolve to the same thread count share
one `ForkJoinPool`. Only one `parallel()` may be in flight per thread
pool, so a pool and the mutex serializing calls on it are one object
(`PoolSlot`): every engine method takes its pool's mutex for the
duration of the call. Engines sharing a pool therefore take turns, and
engines in different pool groups run at the same time. `ncolor._engines`
uses that to thread the module-level functions: a lone call takes the
full-width engine, while overlapping calls are bound to narrower engines
whose threads sum to about one machine. The wide engine sits out while
anything else is in flight, since running it alongside the narrow ones
measured slower than serial, and engines are bound per thread rather
than borrowed per call, since a lock on that path cost more than the
call.

Overlapping calls always get engines of their own; there is no
per-machine verdict behind it, and nothing cached. An earlier version
measured the two arrangements once per machine and remembered the
answer. Sweeping four hosts across eight image sizes showed why that was
wrong: the better arrangement is a property of the image at least as
much as of the machine. On an 8-core i9 splitting ran 1.3x faster at 512
by 512, 0.8x at 1024, and 1.1x at 4096; on a 16-core Ryzen it ran 2.4x
at 512 and 0.9x at 2048. A verdict measured at one size and cached for
the life of the machine is therefore fitted to whichever size happened
to be measured, and 1024 (the calibration size) is close to the worst
case on two of the four hosts. Averaged over sizes, splitting pays on
every machine tested, by 1.07x on the i9, 1.3x on the Ryzen, 1.7x on an
18-core M5 Max and 1.9x on a 64-core Threadripper; the worst single
measurement is 0.76x. `NCOLOR_MAX_ENGINES=1` turns it off. Two
alternatives were tried and rejected. A cheaper non-concurrent proxy
(parallel efficiency at one call, two widths) predicts splitting on all
four hosts including the ones where it then loses, because it cannot see
that concurrent calls multiply the working set. And a floor on threads
per engine does not exist: two threads per engine is fine on three of
the four hosts, so the i9's regression band is not thin slicing. The
mutex is taken only after the GIL is
released, so a thread waiting on it can never block one that needs the
GIL to finish. Both engines keep the working set of the largest image they
have seen; `ncolor.release_buffers()` frees it.

The headers under `cpp/` have no Python dependency; only `binding.cpp`
does. `cpp/example_standalone.cpp` runs the pipeline from plain C++; see
[cpp/README.md](cpp/README.md).

### Kernel files (under `cpp/`)

| file | role |
|---|---|
| `expand.hpp`, `expand_lp.hpp`, `chamfer.hpp` | ND Lp Voronoi expand (Saito-Toriwaki L1 + Felzenszwalb L2) |
| `axes.hpp` | Expansion along chosen axes: the other axes are folded into one leading axis that no sweep visits |
| `expand_clean.hpp` | Antipodal-bridge test + despur cascade fused with expand (the default `"clean"` mode); only removes pixels that expansion added |
| `connect.hpp` | `find_pairs` adjacency scan (dual-emit hard + soft) |
| `cc_label.hpp` | Connected-components labeling (drop-in for `skimage.measure.label`) |
| `label_runs.hpp` | Number labels 1..N and the separate pieces of each, from runs of pixels, in any number of dimensions |
| `format_labels.hpp` | Compact non-sequential labels to `1..N`; range-checked parallel casts from bool, any integer width and float |
| `color.hpp` | BFS coloring + Welsh-Powell + repair |
| `picker.hpp` | The coloring picker that `label` and `color_graph` run. A greedy pass with the number of colors asked for settles many images. Otherwise it starts from a valid greedy coloring and looks for one color less at a time, with many short independent searches on what is left after setting aside the vertices that can always be colored last. The lowest-numbered success wins and searches are limited by counted work, so the coloring depends on neither the thread schedule nor the clock |
| `evict.hpp` | The search itself: color the most constrained vertex next and, when every color is taken, evict the neighbors that cost least |
| `too_few.hpp` | Proves that a graph needs more colors, from the up to 64 vertices a failed search fought over most, so that the other searches can stop |
| `clique_lb.hpp`, `work_budget.hpp` | Clique lower bound on the number of colors; the work limit every search charges to |
| `kempe_sa.hpp` | Separately exposed Kempe-chain simulated annealing refinement |
| `soft_color.hpp` | Corners first (four cells at a point get four colors if possible), then soft-edge local search (ILS + triangle weights), which remembers the Kempe chains it ruled out |
| `blocks.hpp` | Colors graphs of 60,000 or more cells in blocks of neighboring cells, many at once, with the code above. Color names are swapped within blocks so that they go together, and blocks shifted by half settle what still clashes. If that fails, the graph is colored whole. The blocks depend on the graph alone, so the coloring does not depend on the thread count |
| `recolor.hpp` | Keeps an earlier coloring on a changed graph: repair, then the smallest Kempe swaps, then a short `evict.hpp` search |
| `engine.hpp` | `Solver` and `ExpandEngine`, the option structs, and input checks |
| `ncolor_c.h`, `ncolor_c.cpp` | C interface, also the WebAssembly entry points |
| `delete_spurs.hpp`, `delete_spurs_labels.hpp`, `fast_despur.hpp` | Skeleton spur / 1-voxel-thick bridge removal |
| `geometry.hpp`, `dispatch.hpp` | Graph adjacency helpers and dtype dispatch |
| `threadpool.h` | Persistent fork-join pool with wait-on-address idle |

### Why the engine is structured this way

A few choices that aren't obvious from the code itself:

1. **Persistent thread pool.** Workers live for the engine's lifetime,
   so per call we pay only `enqueue + condition_variable::notify`
   (microseconds), not `pthread_create`. The earlier numba
   `@njit(parallel=True)` model paid 14–43 ms of fan-out per parallel
   region on high-thread-count x86 hosts; the C++ pool avoids that
   structurally.
2. **Kernel wait-on-address idle path.** After a spin window of about
   100 µs, which covers the serial stretches inside one call,
   idle workers park via `__ulock_wait` (macOS) / `futex` (Linux) /
   `WaitOnAddress` (Windows). Replaces both the earlier `yield()`-based
   loop (which caused a `swtch_pri` storm consuming ~1700–1800% CPU
   across idle workers on macOS) and the intermediate `sleep_for(5ms)`
   fallback (whose ~10 ms macOS scheduler-tick rounding regressed small
   parallel jobs by 60 to 100×). The spin uses `isb` on arm64: `yield` is
   a no-op there, so the window lasted 2 µs and every parallel step paid
   about 20 µs to wake parked workers instead of 1.
3. **Persistent scratch buffers** on `ExpandBuffers` (envelope stack,
   double-stack, transpose). `expand_labels` gets called with the same
   shape repeatedly across a session, so allocations amortize to zero.
4. **Divisionless pop comparison** in the Felzenszwalb envelope phase-1:
   `sv > z[top]` rewritten as `numer > z[top] * denom`, saving one FP
   divide per stack pop. Only the final break iteration computes
   `sv = numer/denom`.
5. **Segmented phase-2 fill** in the envelope: each parabola's domain
   is a contiguous range `[ceil(z[j]), ceil(z[j+1]))`. Lifting
   `lblstk[j]`, `g[j]`, `v[j]` to per-segment loop invariants lets the
   compiler emit clean NEON/AVX2 vector stores that the original
   interleaved while-form blocked.
6. **Parallel pairwise tree merge** of per-thread `find_pairs`
   hashtables. The reduction runs in `log₂(n_threads)` parallel rounds
   instead of the linear `O(n_threads × ht_size)` serial merge the
   numba version used.
7. **Dual-emit `find_pairs`** kernel
   (`find_pairs_dual_nd_unpadded`). Emits both base and delta (soft)
   pairs in a single cache-warm pixel walk, dropping the auto-soft
   build cost from a second full scan to ~the difference between the
   soft and hard offset counts.
8. **One search with rising costs.** A tabu search, an exact search, and a
   DSATUR pass used to share the hard graphs. Evicting the neighbors that
   cost least from a DSATUR coloring does the work of all three. A search
   that fails does so because it keeps evicting the same few vertices, so
   each eviction raises that vertex's cost by a sixteenth. On graphs that
   need an extra color otherwise, this raised the share of 8 ms searches
   that succeed from about 72% to 97%, and 16 equal searches now do what
   took a schedule of short and long restarts.
   How long to search follows from the graph, not from a fixed time. A
   search that succeeds takes the work of two passes over the graph or
   less in 95% of cases, so each gets five. When one fails, the
   costs show which vertices it fought over, and an exact search of up to
   64 of them often proves in some 0.1 ms that no coloring exists. A 3D
   image of 120 cells that needs 7 colors took 2.4 ms to color with 8
   threads and now takes 0.3 to 0.6 ms.
9. **Range-checked casts.** Every entry point works on int32 labels.
   Inputs that can hold larger values (int64, uint32, uint64, float)
   are checked while they are cast, one compare per element folded
   into a pass that is memory-bound anyway. A value that does not fit
   raises `OverflowError` from the engine; `label` and `format_labels`
   then compact the array with `numpy.unique` and retry. Before this,
   a label of 2^31 wrapped negative, the format pass took it for
   background, and the cell silently vanished.
10. **SIMD by target, not by hand-picked flag.** The envelope fill and
    the 4x4 transpose have NEON (arm64), AVX2 (8-wide, when the build
    targets it) and SSE (4-wide, any x86_64) variants. The SSE lane
    multiply is one instruction from SSE4.1 up and an SSE2 emulation
    below, so the plain-baseline and MSVC builds get the vector path
    too; the x86_64 wheels are built for x86-64-v2, the floor NumPy 2
    already assumes.
11. **No debug info in the wheels.** Python's own CFLAGS carry `-g`;
    the manylinux `.so` was 27 MB of which 25 MB were `.debug_*`
    sections. `-g0` plus `--strip-all` on Linux bring the wheel from
    6 MB to under 1 MB with no effect on the generated code.
12. **The bridge scan walks lines, not pixels.** The subspace the
    antipodal test runs over is always the trailing axes, so its last
    axis is the unit-stride axis and every chunk is a whole number of
    lines. Along a line only the innermost coordinate changes, so which
    neighbor offsets stay in bounds is fixed except at the two end
    pixels. The interior run therefore needs no bounds checks: its
    same-label face count is accumulated one offset at a time in a
    loop the compiler vectorizes, and neighbors are re-read only for
    pixels whose count is exactly two (cell boundaries). The end pixels
    and lines shorter than three go through the generic path. Nothing
    depends on the number of axes; validity comes from the offset
    vectors. Per-pixel bounds-check loops were what made this pass 3 to
    5 times the cost of the plain expand on Apple Silicon. The merged
    bridge queue is sorted before the peel-back so the result does not
    depend on which thread finished first.
13. **The adjacency scan reads few neighbors.** The default soft kernel
    has 12 forward offsets in 2D and 33 in 3D, but almost none need
    reading. Take a pixel x (label A), its neighbor y at offset o (label
    B), and z, one step from x toward y along any axis o uses. If z
    carries A, the pair also shows at the shorter offset from z to y; if z
    carries B, it shows between x and z. Both are offsets of the same
    kernel, so by induction on length the pair is found without o, unless
    every such z is a third label or background. The scan therefore
    sweeps each axis once for pixels whose unit neighbor differs (a
    vectorized compare, equal stretches skipped eight pixels at a time),
    and only those look further. Their longer offsets are grouped by the
    step along a second axis, and one read rules out a whole group, so a
    flat boundary costs a handful of reads instead of 33. A soft pair
    whose shorter route is a hard pair is itself a hard pair, and those
    are removed from the soft set at the end. The argument holds for any
    dimension, connectivity, radius, and wrapping, and the native tests
    check it against exhaustive enumeration.
14. **The fused scan's tables grow.** How many distinct pairs an image
    holds is not known before the scan: a few per cell when sparse,
    about 7 when cells are packed like tissue in 3D. A size fixed in
    advance fails one way or the other. Too small, the table filled and
    every new pair searched all of it (3 s on a 256^3 volume). Sized for
    the dense case, every worker cleared and merged a copy that large
    (on 64 threads, 10% slower on a sparse 3D image). Each worker's
    table therefore starts at its share of an estimate and is kept at
    most half full: an insert past that is refused, and the line is
    scanned again once the table has doubled. A merge grows its
    destination to fit both inputs first, so it never overflows.
15. **x86 jumps stay inside 32-byte blocks.** On Skylake-derived Intel
    cores (through Comet Lake) the microcode fix for the JCC erratum
    runs any loop whose jump crosses or ends on a 32-byte boundary from
    the legacy decoder. An edit elsewhere in the translation unit can
    move a hot loop onto a boundary: a one-line change to the adjacency
    scan measured 0.79x on sparse images on an i9-9900K for that reason
    alone, and was faster everywhere once aligned. `setup.py` adds the
    alignment option wherever the compiler accepts it for the target
    (a driver flag in Clang, an assembler flag in GCC).

### Scaling pattern across image sizes

The C++ engine wins decisively at small / medium images (`≤ 1024²`)
where the per-call overhead of `@njit(parallel=True)`'s prange dispatch
dominates the actual algorithm work. At `2048²+` both implementations
are increasingly bound by the parabolic-envelope build itself and the
ratio narrows — this is structural, not a regression. Two well-tuned
implementations of the same algorithm converge once the algorithm work
dominates dispatch. The C++ engine's primary value is therefore at
small-to-medium sizes (interactive use, viewer pipelines) and on macOS
(where numba could only build the `workqueue` layer).

### Where the remaining time goes

Milliseconds per stage of `label` with default settings on an M5 Max, for
4,096 packed cells: 32 pixels wide in 2D, 16 voxels wide in 3D.

| case | threads | total | expand | find_pairs | color | soft search | the rest |
|---|---|---|---|---|---|---|---|
| 2D 2048² | 1 | 35.1 | 19.0 | 4.6 | 5.4 | 0.8 | 5.3 |
| 2D 2048² | 8 | 7.7 | 3.2 | 1.3 | 1.0 | 0.8 | 1.4 |
| 3D 256³ | 1 | 421.8 | 228.2 | 71.8 | 81.3 | 8.3 | 32.2 |
| 3D 256³ | 8 | 83.8 | 43.8 | 12.5 | 12.5 | 8.2 | 6.8 |

Expansion takes about half of every row. The search for good soft colors
runs on one thread, so it matters more as threads are added.

## Calibration cache & NAS-mounted source

`ncolor` stores two things in the per-user cache directory resolved by
[platformdirs](https://pypi.org/project/platformdirs/) at
`platformdirs.user_cache_dir("ncolor")`:

1. `smt_threads.json` — the per-host SMT/HT-aware thread count chosen
   by `ncolor._backend._smt.calibrate()`. Keyed by `(hostname, CPU
   model)`. Read on every `Solver()` /
   `ExpandEngine()` construction via `auto_threads()`.
2. `lib/<mtime_ns>_<size>/_impl.<so|pyd>` — only used when the package
   directory is on a network filesystem. The compiled extension is
   copied here and `dlopen`'d locally. See below.

Both paths resolve to the OS-native location:

| OS      | Path                                  |
|---------|---------------------------------------|
| Linux   | `~/.cache/ncolor/`                    |
| macOS   | `~/Library/Caches/ncolor/`            |
| Windows | `%LOCALAPPDATA%\ncolor\ncolor\Cache\` |

### Why the local-disk `.so` cache exists

If you `pip install ncolor` from a wheel (the normal path), the
compiled extension lives in `site-packages/`, which is on local disk
on every reasonable system. The loader in `ncolor._backend.__init__`
fast-paths to a direct `importlib` load and never touches the
platformdirs cache.

The cache only kicks in when the **package source itself lives on a
network filesystem** — i.e., a developer install (`pip install -e .`
or `setup.py build_ext --inplace`) where the source tree is
NAS-mounted (`smbfs` / `nfs` / `UNC`). Two OS-level bugs break direct
loading in that case:

- **macOS smbfs** — `dyld` calls `fcntl()` for code-signature
  validation during `dlopen`, and SMB hangs on those calls; `dlopen`
  blocks indefinitely in `JustInTimeLoader::withRegions`.
- **Windows UNC** — `LoadLibrary` raises *Access is denied* on certain
  server configurations (depends on the share's ACLs).

The loader detects this case (`smbfs` / `nfs` / `afpfs` on POSIX,
`UNC` anchor on Windows) and copies the `.so` / `.pyd` to the local
cache before `dlopen`'ing from there. Cache key is `(mtime_ns, size)`
so a rebuild gets a fresh local path — `dyld` retains stale
path-keyed state from prior failed loads at the same path, so reusing
the same path can still hang. On macOS the loader also strips
`com.apple.quarantine` from the copy.

Net effect: end-users with pip-installed wheels never see this code
path. Developers running an editable install from a NAS-mounted source
tree get transparent local-cache `.so` loading without doing anything.

To clear caches manually:

```bash
# macOS
rm -rf ~/Library/Caches/ncolor

# Linux
rm -rf ~/.cache/ncolor

# Windows (PowerShell)
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\ncolor"
```

The next `import ncolor` will recalibrate (~250 ms) and recopy the
`.so` if needed.
