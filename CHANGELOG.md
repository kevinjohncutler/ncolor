# Changelog

All notable changes to ncolor are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [semantic versioning](https://semver.org/).

## [Unreleased]

## [2.6.0] - 2026-12-29

### Changed

- Images with 60,000 or more cells are colored in blocks, on all cores. This
  step used one core before. An image of 8192 by 8192 pixels with 1.9 million
  cells takes 1.1 s instead of 6.9 s with 16 threads (Apple M1 Ultra). Such
  images can get other colors than in 2.5.0. The colors still depend on
  neither the number of threads nor the machine. Smaller images get the same
  colors as before, and so do colorings with `weight_objective` or `previous`.

## [2.5.0] - 2026-12-26

### Added

- Labels can grow along some axes only. `expand_labels` takes `axes`, the
  axes to grow along, or `exclude_axes`, the axes to leave out. In `label`
  and `prepare_labels` they are `expand_axes` and `expand_exclude_axes`.
  With `expand_exclude_axes=0`, the labels of a movie grow within each
  frame and never into another one, while cells that meet across frames
  still count as neighbors. The C and JavaScript interfaces have the same
  options.
- `split_labels` numbers the separate pieces of each label. It returns the
  image of pieces and, for each piece, the label it came from. C has
  `ncolor_split_labels` and JavaScript `splitLabels`.

### Changed

- `label` and `prepare_labels` color the separate pieces of a label as
  separate cells, so one label can show in more than one color. A label in
  pieces can touch any number of others, and such 2D images needed 5 or more
  colors. The four color theorem covers connected cells, and they now get
  four. Pixels that meet at a corner count as connected. A mask that is only
  true and false is colored by its components. `split=False` keeps one color
  per label. `label` always does when it refers to cells by label: with
  `return_lut`, `extra_edges`, or `soft_extra_edges`, and in C and JavaScript
  also with `previous` or `track_labels`, or without an output image.
- Tables that count cells now count each piece: `n_labels` and
  `color(return_lut=True)` of prepared labels, and in C and JavaScript `lut` of
  `label` with an output image. The first piece of every label has the number
  the label had, and further pieces follow. `split_labels` tells which label
  each piece came from, and `split=False` gives the tables of 2.4.0.
- The search for a coloring is simpler and usually finds fewer colors. It
  starts from a valid greedy coloring and removes one color at a time with
  a few independent searches of one kind, instead of a series of different
  ones that each added a color when they failed. Dense 3D images typically
  take 7 or 8 colors instead of 9, and large 2D images of tightly packed
  cells reach 4 more often. Many images get different colors than before.
- Where four cells meet at a point, `label` looks for a coloring in which
  all four differ, without using more colors for it than `n` or than the
  cells that touch need. A regular grid of cells now gets a pattern of four
  colors with no two alike at a corner.
- Dense 3D images and higher are faster to color, up to 2x with 8 threads. The
  last step, which keeps cells that nearly touch apart, now remembers what it
  ruled out until a cell involved changes color.
- Images that need more colors than asked for no longer wait out a fixed search
  time. A search gets as long as the graph is large, and stops early where a
  few of the cells can be shown to need more colors by themselves.
- `max_depth` is now either 1, which allows no more colors than `n` or a
  clique needs, or anything larger, which allows as many as necessary.
- In C++, `pick_coloring` lost the arguments it no longer uses, and `hea.hpp`,
  `tabucol.hpp`, and `bb_dsatur.hpp` gave way to `evict.hpp`.

### Fixed

- Cells that touch no longer share a color where they are very thin. The
  clean-up after expansion also removed one-pixel-wide parts of the cells
  themselves, so `label` could miss that two cells touch, give both one
  color, and still report 0 conflicts. A grid of one-pixel cells came back
  in a single color. Clean-up now only removes pixels that expansion added,
  in `expand_labels` as well. Some images need one color more as a result.
- The same graph gets the same coloring however busy or slow the machine
  is. The coloring searches used to stop after a fixed time, so with little
  processor time a hard graph could come back with another valid coloring,
  or with one color more. They now stop after a fixed amount of work.
- `color_graph` and `label` could return a coloring left over from an
  earlier call on the same engine when the two graphs were nearly equal.
  It was valid, but not the one a new engine gives.
- Graphs whose vertices have dozens or hundreds of neighbors get a valid
  coloring, up to the limit of 255 colors. 1000 vertices with 300 neighbors
  each used to take 24 seconds and come back with conflicts, and now take
  less than 0.1 seconds.

### Performance

Measured against 2.4.0 on an Apple M5 Max, over 21 synthetic and sample
images: `label` is 1.21x faster on average with 8 threads and 1.27x with one.

- 65,536 small square cells: 74.0 to 19.4 ms with 8 threads.
- Long thin cells, 1024 x 1024: 3.5 to 1.8 ms.
- Dense 3D tissue, 192 x 192 x 192: 142 to 72 ms.
- The slowest changes, with 8 threads, are 5 to 10% on a few images.

No image needed more colors than before, and four of the five 3D ones needed
one fewer.

## [2.4.0] - 2026-12-24

### Added

- WebAssembly build of every tool, for browsers and Node, with one thread
  or several, and as a single file. The same call gives the same bytes as
  in Python. It is on npm as `ncolor-wasm`. See `js/README.md`.
- WebGPU path for 2D label images that already live on the GPU, with the
  same result as `label`.
- C interface, `cpp/ncolor_c.h`, and C++ classes in `cpp/engine.hpp`.
- From C, C++, and JavaScript, a coloring can start from the previous
  frame's colors, so cells in a time series or simulation keep theirs.

### Changed

- `label` and `prepare_labels` with `format_input=False`, `regionprops`,
  and `color_graph` without `n_vertices` refuse numbers far beyond what
  the input can hold. Tables are sized by the largest number, so one stray
  label of a billion used to ask for hundreds of gigabytes.
- One thread runs the same coloring search as several threads. It used to
  run a different one, so `label` could color an image differently on one
  thread. All 22 benchmark images now get the same coloring at 1 and 8
  threads. Graphs hard enough to reach the search's time limits can still
  differ.
- `connect` returns its pairs sorted. The pairs are the same as before, but
  used to come in hash table order. Sorting costs about 0.3 ms for a dense
  128 x 128 x 128 volume.
- The environment variable `NCOLOR_NO_INTERIOR_SKIP` is gone, along with the
  scan it controlled.

### Performance

Measured against 2.3.0 on an Apple M1 Ultra and an AMD Threadripper PRO
3995WX.

- The adjacency hash uses both labels of a pair. It ignored the lower one,
  so a region with a high label that touches many cells made every insert
  walk past all of its neighbors. With 16,384 cells and the region around
  them numbered last, `label` on one thread drops from 1016 ms to 17 ms.
- `expand_labels` and `label` sweep only the gaps between cells: up to
  2.2x faster expansion on one thread for densely packed images, and no
  change on sparse ones.
- On one thread, images that need a deeper color search are much faster:
  two of the 22 benchmark images went from 164 to 13 ms and from 203 to
  45 ms. Abstract graphs that reach the time limits take up to 1.6x as
  long.

The next entries were measured on an Apple M1 Ultra and an M5 Max. On top of
the ones above, they make `label` 1.15x to 1.75x faster on one thread, most for
dense 3D tissue, with the same colors.

- The neighbor scan compares whole rows at a time, and looks at longer
  offsets only where the shorter ones found a border.
- The coloring kernel keeps the colors of a vertex's neighbors in one
  machine word when the palette fits.
- The tabu search tracks which vertices are in conflict instead of looking
  for them among all vertices in every step.
- On Apple Silicon, idle workers wait long enough to catch the next step.
  They used to go to sleep after about 2 microseconds, and waking them cost
  about 20 microseconds per step.

## [2.3.0] - 2026-09-27

### Added

- `ncolor.prepare_labels` and `Engine.prepare_labels` return a
  `PreparedLabels` snapshot that stores the formatted raster and its
  adjacency graph once, so repeated `color()` calls with a different color
  target, search depth, or palette skip formatting, expansion, and
  adjacency search.
- `Engine.connected_components`, `Engine.regionprops`, and
  `Engine.delete_spurs` give explicit worker control for those operations.

### Changed

- `format_labels` honors `background=`. With `ignore=True`, source `0`
  stays an ignore marker, `1` is background, and cells are numbered
  from 2.
- `n` outside 1 to 255 and `max_depth` below 1 raise `ValueError`. The
  picker can expand its palette up to 255 colors.
- `connected_components` defaults to `conn=min(2, ndim)` and runs on the
  engine pool.
- Binary `delete_spurs` treats any nonzero value as foreground.
- Geometry labeling validates `tolerance` and `min_shared_length`. Edge
  arrays accept boolean and integer-valued float dtypes.

### Fixed

- An exception raised in a worker thread propagates to the caller
  instead of being lost.
- Search deadlines use a monotonic clock.
- A custom `de_table` is padded when the palette grows during escalation.

### Performance

The first entries were measured against 2.2.0 on 2026-09-17 on an Apple M5
Max and an AMD Ryzen 9 7950X; the entries after them give their own
measurements. BENCHMARKS.md compares the current code with 1.5.3.

- `label` with default settings: 1.00x to 1.19x the speed of 2.2.0 on 4
  workers and 1.00x to 1.21x on one. The largest gains are on large,
  sparse images.
- `expand_labels`: 1.02x to 1.18x on one worker.
- `connected_components` splits large masks into slabs that are labeled in
  parallel and merged: 1.6x to 3.1x faster on 4 workers, and 0.95x to 1.08x
  on one.
- `regionprops` scans pixel ranges in parallel, which it never did before:
  up to 4.1x faster than 2.2.0 on 4 workers, and up to 4.8x faster than the
  serial scan at 8. Wide labelings use fewer workers to bound scratch
  memory, and beyond roughly 600k labels in 2D the scan stays serial.
- Thin-component seams, one-byte label formatting, and weighted feature
  transforms use new kernels.
- Fixed slowdowns introduced during this cycle in soft-constraint search
  and in formatting labels with sparse IDs.
- The combined hard and soft adjacency scan in `label` sized its tables
  once for the whole image and gave every worker a full copy. Cells
  packed like tissue in 3D have about 7 edges each, more than the hard
  table held, so it filled, every new edge searched all of it, and the
  scan reran. Tables now start at each worker's share and double when
  half full, so neither the overflow nor the cost of copies sized for the
  worst case remains. Output is identical. A 192 x 192 x 192 volume of
  10,900 cells labels in 346 ms instead of 1564 ms on an i9-9900K (4.5x)
  and 230 ms instead of 1683 ms on an M1 Ultra (7.3x); 65,536 small
  tiles in 123 ms instead of 234 ms (1.9x).
- The adjacency scan skips a table insert that repeats the previous key:
  4% to 24% faster on dense 2D and 3D images.
- x86 builds keep jumps inside 32-byte blocks when the compiler supports
  it. On Skylake-derived Intel cores (through Comet Lake) the microcode
  fix for the JCC erratum runs any loop whose jump crosses such a
  boundary from the slow legacy decoder, so code layout alone could cost
  a kernel 20%. The skip above measured 0.79x on sparse 2D images on an
  i9-9900K until aligned. Windows x86 builds get MSVC's equivalent,
  `/QIntel-jcc-erratum`: 1.035x on an i7-7820HQ (Kaby Lake), nothing slower.
- The color picker computes the exact clique number of the adjacency
  graph and starts at that many colors, since no smaller count can
  work. The bound used to be a dense N x N bit matrix, limited to 8000
  cells and stopped at one more than the requested count, so larger
  graphs failed a full attempt at every count below it: about 80 ms at
  4 colors for 20,000 cells packed like tissue in 3D, whose clique
  number is 6. The search now works one small neighborhood at a time,
  has no size limit, and skips graphs with no clique larger than the
  requested count almost for free. `label` is 1.08x to 1.14x faster on
  a 192 x 192 x 192 volume of 10,900 cells and 1.08x to 1.11x on
  filaments. The number of colors is unchanged on every input measured;
  3 of 22 benchmark images now receive a different, equally valid
  coloring because the successful attempt runs with a different seed.
- Soft-constraint search remembers Kempe chains it has already rejected
  until a color changes, since every member of a chain reaches the same
  chain. Output is unchanged, and the search is 1.2x to 1.7x faster on
  the densely packed 2D and 3D images measured.

## [2.2.0] - 2026-09-10

### Fixed

- Clean expansion ignores singleton axes when deciding whether a swept
  subspace can contain bridges, preserving results when singleton axes
  are inserted anywhere in an array.
- Adjacency and connected-components kernels support up to 64 axes.
  Inputs above the supported rank raise instead of returning missing
  edges or overflowing the fixed coordinate buffer.
- `wrap=True` now reaches clean L1/L2 expansion, bridge classification,
  and the peel-back cascade, including the default `label()` path.
- Cleanup retains graph vertices for cells whose original pixels are
  restored in the output, preventing out-of-range color LUT reads.
- Lazy neighbor recounts no longer double-count queued removals during
  cleanup. This can preserve pixels that were previously over-pruned.
- Neighborhood radius values above 127 raise rather than overflowing
  the offset representation; large neighborhood/padding sizes are
  checked before overflowing their integer representation.

### Performance

- Face-only label cleanup builds only face offsets. Full-neighborhood
  antipodal partners use direct indexing instead of quadratic searches.
  Both cleanup modes stop scanning a voxel's neighborhood as soon as
  neither removal rule can still apply: face-only cleanup on a 3D image
  runs 3.1x faster than 2.1.1, full-neighborhood cleanup 1.45x.
- Adjacency generation visits only offsets allowed by connectivity,
  omits singleton-axis offsets, and counts neighbors combinatorially.
- Removed unused 2D clean-expansion implementations and corrected the
  public descriptions of N-D cleanup.

## [2.1.1] — 2026-09-07

Follow-ups on the 2.1.0 geometry front end, found while checking it against
the request in [#2](https://github.com/kevinjohncutler/ncolor/issues/2).

### Fixed

- **`geo.label(geoseries, return_frame=True)` dropped the CRS and the
  index.** A `GeoSeries` has no `.assign`, so that path rebuilds the frame
  from the geometry list rather than copying the input, and it was
  rebuilding it bare: the result came back with `crs=None` and a fresh
  `RangeIndex`, which then writes an unprojected file and breaks any
  later join on the original index. Both are carried across now. A
  `GeoDataFrame` input was never affected (it is copied), and a bare
  geometry list has neither to carry.
- **A DataFrame with no active geometry column failed with a misleading
  error.** `.geometry` raises on such a frame, so the GeoPandas
  duck-typing declined it and the input fell through to the generic
  iterable path, which iterates a DataFrame's *column names* and reported
  "cannot interpret str as a geometry". It now says the geometry column
  is not set and how to set it. Same for a plain pandas DataFrame.
- **`color_graph` silently wrapped vertex ids at or above 2^31.** The
  cast to int32 turned them negative (dropped as out of range) or landed
  them on a different, valid vertex, quietly coloring a different graph
  than the one passed in. Easy to hit by handing it 1-indexed label IDs
  from a large segmentation instead of 0-indexed vertices. Both `edges`
  and `soft_edges` are now range-checked and raise `OverflowError`,
  matching the label-image casts.

### Documentation

- `geo.label`'s `column` kwarg documents that it replaces a column of the
  same name in the returned copy; the input frame is never modified.

## [2.1.0] — 2026-09-07

### Added

- **Vector-geometry support (`ncolor.geo.label` / `ncolor.geo.connect`).**
  Colors polygons directly, so data that starts out as vectors is never
  rasterized to get a coloring. Accepts a GeoPandas `GeoDataFrame` or
  `GeoSeries`, a GeoJSON file / string / `dict`, a list of Shapely
  geometries, or any object with a `__geo_interface__`, and returns a
  `uint8` color per feature in input order (0 for missing or empty
  geometries), or a `GeoDataFrame` with `return_frame=True`.
  Adjacency is read off the geometry with a Shapely `STRtree`:
  - `min_shared_length` (default `0.0`) requires a shared *border*
    rather than a point of contact, so corner-only touches do not
    constrain the coloring. That is the raster `conn=1` rule in vector
    form, and it is what keeps a planar partition 4-colorable. `None`
    counts point contacts and then 5 colors are likely.
  - `tolerance` treats features within a distance of each other as
    touching, for polygons left with hairline gaps by vectorization or
    reprojection. The analogue of `connect_radius`.
  - Pairs the filters reject are fed to the soft-constraint pass, so
    near-misses still differ in color where that is free.
  Requires Shapely 2.0+: `pip install "ncolor[geo]"`. GeoPandas is
  optional; GeoDataFrames are recognized by duck-typing.
  Resolves [#2](https://github.com/kevinjohncutler/ncolor/issues/2).
- **`ncolor.color_graph(edges, n_vertices=...)`.** The picker, decoupled
  from any image: colors an abstract graph from a 0-indexed `(M, 2)`
  edge list, with optional `soft_edges`. Backs `ncolor.geo.label`, and is the
  entry point for adjacency built by anything else (a mesh, a region
  adjacency graph from another library). Duplicate, reversed, self and
  out-of-range pairs are normalized away. Exposed on the C++ engine as
  `Solver.color_graph`.
- **Bool, float and uint64 inputs.** `label`, `connect`, `format_labels`,
  `expand_labels` and `connected_components` accept `bool` masks,
  `float32` / `float64` label arrays (as segmenters such as cellpose
  emit; values are truncated toward zero) and `uint64`, alongside the
  integer dtypes already supported. The cast to the engine's int32 runs
  in parallel inside the call; `expand_labels` no longer pays a
  single-threaded `numpy.astype` pass first.
- **`ncolor.label` threads by itself, and `ncolor.Engine` for doing it
  by hand.** Every call shared one thread pool, and only one call may be
  in flight per pool, so calls from several threads took turns:
  threading four images through the module-level functions ran no faster
  than doing them one after another (measured 1.03x). Now a lone call
  gets the full-width engine as before, while calls that overlap are
  handed narrower engines whose threads add up to about one machine.
  Four threads through plain `ncolor.label` run 1.3 to 2.2x faster than
  the same work in sequence on an 18-core machine, with nothing asked of
  the caller; when the parallel phase ends, calls go back to full width.

  Two things had to be true for that to pay off, and both were measured
  rather than assumed. Running the full-width engine alongside the
  narrow ones is the worst of both and was *slower* than serial (0.65x),
  because the pools spin against each other, so the wide one sits out
  while anything else is in flight. And an engine is bound to its thread
  rather than borrowed per call: handing one lock between four threads
  cost 2.3 ms a call, several times the work itself.

  Nothing is measured or configured for this, and that took some
  finding out. Overlapping calls are always given engines of their own.
  Whether that beats taking turns was swept over four machines and eight
  image sizes, and the better arrangement turns out to be a property of
  the image at least as much as of the machine: on an 8-core i9 it ran
  1.3x faster at 512 by 512, 0.8x at 1024, and 1.1x at 4096, and on a
  16-core Ryzen 2.4x at 512 and 0.9x at 2048. Any verdict measured once
  and cached is therefore fitted to whichever size was measured. An
  earlier version of this release did exactly that and cached the wrong
  answer for two of the four hosts, because it measured at 1024, which
  is near their worst case. Averaged over sizes, splitting pays on every
  machine tested: 1.07x on the i9, 1.3x on the Ryzen, 1.7x on the M5 Max
  and 1.9x on the Threadripper, with a worst single case of 0.76x.
  `NCOLOR_MAX_ENGINES=1` turns it off and restores taking turns.

  Engines are built only when calls actually overlap, so a
  single-threaded program still holds exactly one. At most
  `NCOLOR_MAX_ENGINES` (4 by default) are created, which bounds the
  worker threads and the memory alike, since each keeps the working set
  of the largest image it has seen (roughly 20 bytes per pixel).
  `ncolor.Engine` is the same thing under the caller's control, for
  sizing the threads by hand or running more workers than the limit.
- **`ncolor.release_buffers()`.** The engines keep the working set of the
  largest image processed so far (about 22 bytes per pixel for `label`)
  allocated between calls. After one whole-slide image that is
  gigabytes of resident memory; this gives it back. The thread pool is
  kept.
- **Wheels for CPython 3.15 and for Intel Macs** (`macosx_x86_64`), and
  the Windows ARM64 wheel is now documented.
- **`bench/bench_hosts.py` and `bench/run_host_bench.sh`.** A cross-host
  regression benchmark that records per-stage timings with host, CPU,
  thread count and compiler metadata, builds the tree on a remote
  machine and compares two tags. Every performance change below was
  checked with it on an Intel i9-9900K, a Ryzen 9 7950X, a Threadripper
  PRO 3995WX, an M1 Ultra, an M5 Max and a Windows 11 VM.

### Changed

- **The clean expand's bridge scan is 5 to 12x faster, and its output
  no longer depends on the thread count.** The antipodal-bridge scan
  that `expand_mode="clean"` runs after each axis sweep walked every
  pixel with a per-neighbor bounds-check loop and a mixed-radix
  coordinate counter: branchy scalar code that Apple Silicon in
  particular ran poorly (the clean expand cost 3 to 5 times the plain
  one on an M5 Max and an M1 Ultra, against 1.1 to 1.35 times on x86).
  The scan now walks the image one line at a time: which neighbor
  offsets stay in bounds is settled once per line, the interior of the
  line accumulates its same-label face count in a straight loop that
  vectorizes on NEON and SSE alike, and neighbors are re-read only for
  the few pixels whose count is two. Still one N-dimensional
  implementation driven by the offset tables, with no per-dimension
  special case, and bit-identical output on 400 test images. Because
  threads claim scan chunks in arrival order, the merged bridge queue
  used to vary run to run and the peel-back cascade with it (a few
  pixels per image); the queue is now sorted, so the parallel result
  equals the serial one. `label` at 2048 squared went from 12 to 6 ms
  on an M5 Max and from 38 to 10 ms on an M1 Ultra; the x86 hosts gain
  7 to 29% on `label`. The barrier-aware L2 sweep also gained the
  strided-slab path the plain sweep already had for 3D, and a header
  edit now triggers a rebuild (`setup.py` lists the headers as
  dependencies).
- **The soft-kernel adjacency scan skips cell interiors.** The fused
  hard-plus-soft `find_pairs` read every soft-radius offset for every
  pixel: 12 reads per pixel in 2D and 33 in 3D with the default
  `soft_conn=2, soft_radius=2`. A pixel whose distance-1 neighbors all
  carry its own label now skips the distance-2 offsets: any pair those
  could yield is also seen from the neighbor one step toward the far
  pixel, as a hard pair or as a distance-1 soft pair, so the pair set
  is unchanged (verified on 426 image and kernel combinations,
  wrap-around included). Soft pairs that are also hard pairs are now
  dropped from the soft set; they can never be violated and only
  distorted the soft weights (color counts and soft-violation counts on
  the reference images are unchanged). `find_pairs` at 2048 squared
  went from 2.1 to 0.9 ms and at 256 cubed from 33 to 21 ms on an M5
  Max. The skip is exact only up to soft radius 2 and is disabled
  automatically beyond that; `NCOLOR_NO_INTERIOR_SKIP=1` disables it
  for comparisons. The clean expand also keeps its per-pixel
  neighbor-count buffer between calls instead of allocating and zeroing
  it on every call, and its barrier-aware fill is a masked SIMD loop.
- **One thread pool for the whole package.** `Solver` and
  `ExpandEngine` instances that resolve to the same thread count share
  a single `ForkJoinPool`, and the format engine is the expand engine.
  A process that touched `label`, `expand_labels` and `format_labels`
  used to hold three pools (52 parked threads on an 18-core machine);
  it now holds one.
- **x86_64 wheels are built for x86-64-v2** (SSE4.2 / POPCNT, CPUs from
  2009 on, the same floor NumPy 2 assumes) and carry no debug info. The
  Linux wheel was 27 MB of which 25 MB were `.debug_*` sections; it is
  now under 1 MB. The SSE fill in the expand kernel previously compiled
  out of every x86 wheel (it was gated on SSE4.1, which the baseline
  build never defines and MSVC never defines at all); it is now on for
  every x86 build, with an SSE2 fallback for the lane multiply, an AVX2
  8-wide variant when the build targets it, and an SSE 4x4 in-register
  transpose matching the NEON one. Expand is 5 to 35% faster on the
  x86 hosts above; arm64 is unchanged.
- **Windows core count without `wmic`.** Microsoft removed the WMIC
  utility from Windows 11 24H2. The SMT calibration read the physical
  core count and CPU model through it and fell back to the logical
  count when it was missing, so recent Windows installs ran
  SMT-doubled, the case the calibration exists to avoid. The count now
  comes from `GetLogicalProcessorInformationEx` and the model from the
  registry.
- **`Solver(fraction)` rounding** is documented as round-half-up; the
  test that assumed Python's half-to-even rounding was wrong on hosts
  where the product lands on .5.

### Removed

- **The last dimension-specific code paths.** The package's rule is one
  ND implementation per kernel, and four things broke it. Two were dead:
  the `_backend.fast_despur` and `_backend.find_pairs_with_face_count_2d`
  exports were never called from Python or the tests, and the header
  behind the second (`connect_with_face_count.hpp`) had no other user;
  both exports and that header are gone. Two were live 2D
  specializations sitting beside an ND kernel that was kept as their
  parity reference, in `delete_spurs_labels.hpp` and `fast_despur.hpp`;
  the 2D branches are gone and every dimension runs the ND kernel.
  Verified against the previous binary: the despur paths give identical
  output on 24 (image, iterations, remove_thin) combinations across 2D
  and 3D, and the 2D/3D/4D reference tests pass. Cost on the one
  opt-in path this touches: 0.93 to 1.25 ms on a 1024x1024 image,
  unchanged at 4096x4096.

### Fixed

- **An engine whose threads cannot be created raises instead of taking
  the interpreter down.** Under a memory cap, or with more threads
  requested than the system allows, the pool's constructor threw partway
  through starting its workers and the ones already running were
  destroyed joinable, which is `std::terminate`. That was a core dump
  from Python. Workers now wait at a start gate until every one exists;
  a failure releases and joins them and surfaces as `RuntimeError`. The
  module-level pool also falls back to taking turns on the full-width
  engine when a narrow one cannot be built.
- **`connect()` on sparse label ids no longer sizes its hashtables from
  the largest label.** An image whose 500 cells were numbered up to a
  million got a table for a million: 9.4 ms against 0.7 ms now. Tables
  are sized from the number of distinct labels; the pairs still carry
  the original ids, and compacted inputs are unchanged.

- **A cheap coloring now outranks an expensive one in the picker's
  race.** Deciding the winner by lowest-numbered success meant the race
  waited for every search below the winner, and a search decided the
  expensive way costs about ten times one decided cheaply: greedy plus
  repair returns in roughly 0.1 ms, going on to TabuCol takes roughly
  0.8 ms. A slot now reports which way it won, and a cheap success wins
  over an expensive one whatever the indices, so once any slot has come
  back cheaply every in-flight TabuCol stops at once. Still
  deterministic: the rule is a function of the results, not of the order
  they arrive in. Worth 1.22x to 1.35x on the corpus image that had been
  paying for this, on all four machines, and 1.000x overall across 416
  paired measurements.

- **`label` returns the same coloring every time.** The picker races
  several searches per color count and keeps the lowest-numbered one
  that succeeds, but it abandoned every other search the moment any of
  them landed. That let the thread schedule pick the winner: a
  low-numbered search that would have won was cut off by a high-numbered
  one that happened to finish first, so the same image came back with
  different, equally valid, colorings from one call to the next. It
  showed up as flaky output on a busy machine and only above one thread.

  A search is now abandoned only once a *lower-numbered* one has
  succeeded, which by definition cannot change the answer. The early
  exit is kept, so the race still ends as soon as the lowest slot is
  settled rather than running all sixteen to their budgets.

  Measured against the same tree without the change, 416 paired
  measurements over four machines: 1.004x, which is no change.

  `ncolor.label` is now bit-identical across machines: the same twenty
  images gave byte-identical colorings, and the same number of colors,
  on an Apple M5 Max, an Intel i9-9900K, an AMD Ryzen 7950X and a
  Threadripper 3995WX, at each machine's own thread count (8, 16, 18 and
  64) and at a fixed four. One thread is the exception, and by design:
  it runs the picker's sequential path, a different algorithm rather
  than a different schedule.

- **One `label()` call could inherit the previous call's soft
  constraints.** The engine is a process-global singleton, and the soft
  pair list was cleared by the branches that build one rather than at
  the start of the call. A call using `weight_objective` or
  `min_contact` therefore reused the pairs of whatever image ran
  before; those are label ids of a different image, and the ones that
  happened to fall inside the new label range were applied as soft
  constraints. Out-of-range ids were already dropped, so this was never
  a memory error, but the coloring of the second image depended on the
  first. The list is now cleared before the branch runs.
- **Hard edges could be dropped when the soft kernel did not contain
  the hard one.** The fused scan enumerates one offset set at the soft
  connectivity and radius and marks the subset that is hard, which
  cannot represent a hard kernel with offsets outside the soft one
  (`conn=2, connect_radius=1` against `soft_conn=1, soft_radius=2`, and
  the mirror case). Those combinations now scan each kernel
  independently and subtract the hard pairs from the soft set; the
  fused path is used only when the soft kernel contains the hard one.
- **The fused scan now retries when a hash table fills.** The
  single-kernel scan already doubled its table and rescanned; the fused
  path did not, so a graph with more distinct adjacencies than the
  initial estimate could silently lose pairs. Each table's occupancy is
  reported separately and only the one that filled is doubled.
- **Out-of-bounds read in `wrap=True` adjacency scans** when an axis is
  shorter than the neighbor radius (a `connect_radius` or `soft_radius`
  of 2 on an image with a dimension of 1 or 2): the wrap-around was a
  single subtraction rather than a modulo, so the index could stay
  negative. Found by the pair-set harness; such inputs now wrap
  correctly.
- **Crash on concurrent `expand_labels` / `format_labels`.** 2.0.1
  serialized `label` and `connect`, but the expand and format engines
  were left unguarded and two threads calling them at once corrupted
  the shared pool and took the interpreter down with SIGSEGV. Every
  engine call now takes one process-wide lock in Python, and the C++
  engines hold a mutex of their own inside the GIL-released region as
  a backstop for callers of `ncolor._backend` directly. The
  parallelism inside a call is unaffected.
- **Labels at or above 2^31 silently vanished.** An `int64` or `uint32`
  (or `uint64` / float) array holding such a value was cast to int32
  with a plain `static_cast`; the wrapped value went negative, the
  format pass treated it as background, and whole cells disappeared
  from the output with no error. The cast is now range-checked at no
  extra cost; `label` and `format_labels` compact such inputs with
  `numpy.unique` and retry, and the identity-preserving operations
  (`connect`, `expand_labels`, `delete_spurs`) raise `OverflowError`
  with instructions instead.
- **Hang when the soft pass runs on a one-color palette.** If the hard
  adjacency graph has no edges at all but the soft graph does, the
  coloring is a single color and the soft search's restart loop draws
  "a color other than the current one" by rejection sampling, which
  never terminates when there is only one color to draw. Reachable from
  the shipped raster API: two cells touching only diagonally with
  `expand=False` have no `conn=1` adjacency, yet the auto-built
  `conn=2 / radius=2` soft kernel still emits their pair.
  `soft_local_search` now returns immediately when there are fewer than
  two colors to work with.

## [2.0.2] — 2026-06-19

### Fixed

- **3D Voronoi hang.** The `find_pairs` hashtable probe is bounded, so a
  pathological 3D input can no longer spin forever.

## [2.0.1] — 2026-06-07

### Fixed

- **Concurrent `label` / `connect` crashed.** The `Solver` is a
  process-wide singleton on one pool; calls from several threads are
  now serialized.

## [2.0.0] — 2026-06-02

The headline of 2.0 is a new default expand pipeline (`expand_mode="clean"`)
and an opt-out auto-soft constraint post-pass that together produce
cleaner 4-colorings on real microscopy data. A small number of kwargs
were removed; the major bump captures that surface change.

### Added

- **`expand_mode="clean"`** (now the default). ND Lp Voronoi sweep
  fused with an antipodal-bridge test and a despur peel-back cascade
  in one pass. Subsumes the older expand + despur chain; removes
  1-pixel bridges and ≤1-face stubs as graph barriers to prevent
  K_5-shaped convergence clusters that would otherwise block
  4-coloring.
- **Soft-constraint post-pass** for `ncolor.label()`. New kwargs
  `soft_conn`, `soft_radius`, `soft_extra_edges`:
  - `soft_conn=2, soft_radius=2` (new defaults) auto-build a soft
    kernel as the delta between the hard kernel `(conn,
    connect_radius)` and the richer `(soft_conn, soft_radius)`.
    The picker's 4-coloring is then refined by a local search
    (greedy + Kempe chains + iterated local-search restarts on
    small graphs) that minimizes the count of soft-kernel edges
    sharing a color, without breaking the hard graph.
  - `soft_extra_edges=(E,2) int32` lets callers pass an explicit
    pair list instead of using the auto-build.
  - `solver.get_last_n_soft_violations()` exposes the residual
    soft-violation count.
- **`clean_mask` kwarg** (default `False`): output preserves the
  input mask's foreground / background pattern exactly. The clean
  expand's internal barrier removal stays a graph-only step; the LUT
  is applied to a pre-clean snapshot of the foreground labels. Set
  `clean_mask=True` for the old behavior where barrier zeros surface
  in the output too (useful as a clean + label combined op).
- **`verbose=True`** writes a structured stage-breakdown summary
  (shape, n_used, residual soft violations, total ms, per-stage
  timings) to stderr after the call. 1.5.x's `verbose=True` printed
  a couple of ad-hoc progress lines to stdout — same intent, different
  content and stream.
- **Dual-emit `find_pairs`** kernel (`find_pairs_dual_nd_unpadded` in
  `cpp/connect.hpp`). Emits both base and delta pairs in a single
  pixel walk via a per-pixel routing inner loop. Drops the cost of
  the soft auto-build from a second full scan to ~the difference
  between the soft and hard offset counts.
- **`bb_dsatur` is iterative.** Recursive backtracking blew past the
  512 KB macOS worker-thread stack at N≈3000+; the new explicit
  heap-allocated state stack is safe for graphs of any size.
- **`expand_labels(mode="clean")`** in the Python `expand.py`
  wrapper for callers that want to expand without coloring.

### Changed

- **Dropped Python 3.10 support.** Python 3.10 reached EOL on
  2025-10-31; NumPy 2.3+ already requires 3.11+ and the rest of the
  scientific Python stack is following. The new floor is Python 3.11
  (`requires-python = ">=3.11"`). 1.5.3 wheels remain available on
  PyPI for users still on 3.10.
- **Default `conn=1` and `p=2`** (were `conn=2, p=1`). These match the
  ncolor 1.x defaults and the configuration the clean-expand + auto-soft
  stack was designed around. At the old `conn=2, p=1` the picker hit
  K_5 obstructions on dense microscopy data and fell back to n=5 (62 ms
  on the mm 2k² fixture); the new defaults reach n=4 in ~25 ms and
  achieve K_4=4 on the logo without per-call tuning.
- **Default `expand_mode` is now `"clean"`** (was the pre-2.0 numba
  default, plain Voronoi expand — now selectable as
  `expand_mode="standard"`).
- **Default `soft_conn=2, soft_radius=2`** turns on the auto-soft
  post-pass. Set both to `0` to disable.
- **Threadpool idle wait** now uses a kernel wait-on-address
  primitive (`__ulock_wait` on macOS, `futex` on Linux, `WaitOnAddress`
  on Windows) after a short spin window, replacing both the earlier
  `yield()`-based loop (which caused a `swtch_pri` storm consuming
  ~1700–1800% CPU across idle workers on macOS) and the intermediate
  `sleep_for(5ms)` fallback (whose ~10 ms macOS scheduler-tick
  rounding regressed small parallel jobs by 60–100×). Wake latency is
  now µs-class on every host.

### Removed

- **`offset` kwarg** — in 1.5.x this seeded the BFS picker's RNG
  (`seed = ... + offset`) and the per-attempt starting offset
  (`attempt_offset = offset + attempt`), letting callers ask for a
  different valid coloring of the same input. 2.0's picker races 16
  attempts per `cur_n` internally with offsets `local_depth + idx` and
  takes the lowest-index success, so a single user-controlled seed is
  no longer meaningful. No direct replacement; use `first_seen=True`
  or change `p` if you need a different valid coloring of the same
  graph.
- **`greedy` kwarg** — 1.5.x routed `greedy=True` to a pure-greedy
  coloring path with no repair step. 2.0's picker always does
  BFS + repair + tabucol + bb_dsatur race; there's no "skip the repair"
  shortcut. Drop the kwarg.
- **`experimental` kwarg** — 1.5.x routed `experimental=True` to an
  alternative `render_net_experimental` algorithm. That algorithm was
  not ported to 2.0 and would have been redundant with the
  multi-strategy race anyway. Drop the kwarg.
- **`despur_iters`** and **`despur_remove_thin`** — subsumed by the
  `"clean"` expand mode (now default), which includes its own fused
  barrier removal. The standalone despur pass was a no-op on top.
- **`expand_spur_free`** and **`spur_free_max_rounds`** — legacy
  aliases that pointed to the now-removed `expand_mode="spur_free"`.
- **`expand_mode="spur_free"`** entirely (and the standalone
  `ncolor._backend.expand_spur_free` binding). The BFS-dilation
  kernel built a strictly sparser contact graph than the new
  `"clean"` / `"standard"` modes by aggressively severing at "spur"
  pixels, which silently changed which adjacencies the picker saw —
  on `synthetic_800` the picker would happily return `n_used=3` with
  a very unbalanced [399, 233, 50] cell-count split, because the
  dropped edges made the problem 3-colorable in spur_free's graph.
  Outputs were correct relative to that graph but surprising to
  users who expected full Voronoi coverage.
  Passing `expand_mode="spur_free"` now raises
  `std::invalid_argument`. `cpp/expand_spur_free.hpp` is deleted.
- **`get_lut` public function.** A 5-line wrapper around
  `label(..., return_lut=True)` whose kwargs (and defaults) drifted out
  of sync with `label()`'s — by 2.0-pre it shipped a stale `conn=2`
  default with no `p` kwarg, silently producing different colorings
  than `label(m, return_lut=True)` on identical input. Drop it; use
  `label(..., return_lut=True)` directly. On the C++ pipeline the
  apply-LUT stage is 0.6 ms out of ~25 ms on mm 2k² (and faster than
  the equivalent numpy `lut[mask].astype(uint8)` anyway), so the
  numba-era "skip the apply step" rationale no longer applies.
- **`optimize` kwarg** (with its sole `"two_hop"` value) and the
  underlying `ncolor._optimize` module. The simulated-annealing
  Kempe-swap optimizer was pure Python and ran ~1300× slower than the
  rest of the pipeline (≈10 s on synth_800, scaling to minutes on
  mm-class data). It never had a C++ port; the module docstring
  flagged the gap. With auto-soft now doing global color-balance work
  in C++ at sub-ms-per-cell cost, the two_hop path was strictly
  dominated. `src/ncolor/_optimize.py` is deleted.
- **`format_labels(despur=True)` per-cell Python loop.** The slow
  bbox-cropped iteration over every cell — applying binary
  `delete_spurs` + `connected_components` + region-prop area
  filtering one label at a time — has been replaced by a single C++
  `delete_spurs_labels` pre-pass followed by the same
  `cc_label_per_label` component-splitting path the non-despur
  branch already uses. Behaviorally equivalent for the despur step
  (spurs and 1-voxel-thick interior bridges still removed) and
  faster on inputs with many cells. No public API change.
- **`balance` kwarg** — the Welsh-Powell visit-order path it gated was
  the picker's slot-0 warmup, and that warmup was disabled by default
  earlier in 2.0 dev. With the warmup off, `balance` was a silent no-op
  on every reference image (logo, synthetic_800, mm 2k² fov104) —
  byte-identical colorings at `balance=True` and `balance=False` —
  while auto-soft post-processing already produces strictly better
  color-balance (σ 7.30→2.87 on synth, σ 21.30→13.21 on mm). Slot 0 is
  now a regular BFS race entry like the rest, the warmup machinery
  (`NCOLOR_WARMUP_ENABLE`, `NCOLOR_WARMUP_DEBUG`) is gone, and the
  Welsh-Powell visit-order code path is no longer reachable.

### Fixed

- **`format_labels(clean=True)` min_area threshold is now symmetric.**
  The 1.5.x pipeline used `area <= min_area` for the primary component
  of each label and `area < min_area` for secondary (disjoint) parts.
  At exactly `min_area`, a primary was dropped but a secondary
  survived — same input geometry, opposite outcomes depending on which
  rank a component happened to land in. The threshold is now uniformly
  strict-less-than (`area < min_area`) across ranks: a component of
  exactly `min_area` pixels always survives, both as a primary and as a
  secondary. Matches the 1.5.x README documentation ("remove small
  labels (<9px)"), which was already the secondary-rank semantic.
  Boundary regression test added.
- **`de_table` user-supplied palette no longer segfaults.** The
  `(n+1)×(n+1)` palette override (used with `weight_objective != 0`)
  was being parsed via `py::array_t::ensure()` and `.request()`
  *inside* the GIL-released block, which is undefined behavior — any
  user-provided table reliably crashed the process. Parsing now
  happens before the GIL release, mirroring the pattern already used
  for `extra_edges` and `soft_extra_edges`. The built-in viridis
  default path was unaffected (it never touches Python objects).
- **Hash-table sizing for the soft find_pairs scratch buffer.** A
  hardcoded `1 << 20` HT was 8× larger than needed and dominated
  init / extract cost on small graphs. Now sized to
  `2 × n_fwd_delta × max_label`.
- **`kempe_force_flip` correctness** in the soft-search restart
  shake. A chain-size cap in the force-flip path was leaving
  dangling chain vertices and creating same-color hard edges
  (manifested as `sv_reported < sv_truth` mismatch on mm-class
  data). Force-flip now always completes the entire Kempe component;
  the cap remains only on the greedy `kempe_chain_pass`, which
  *skips* rather than partially applies.
- **`soft_local_search` public return value** is the unweighted
  violation *count*, not the triangle-weighted internal penalty.

### Performance

- **mm 2k² real microscopy (5128 cells, 14.6% fill):** ~25 ms at
  n=4 with auto-soft on — 8.6× faster than PyPI 1.5.3 (216 ms at
  n=5; the numba pipeline can't find a 4-coloring on this input).
  See README bench table and `bench/bench_vs_pypi.py`.
- **Logo K_4 cluster:** now reaches 4 distinct colors at n=4 via
  iterated local-search restarts + triangle-count edge weights in
  the soft search. Previous greedy single-Kempe was getting stuck
  at K_4=3 on the canonical 4-cell convergence cluster.
- **Right-sized soft HT + scratch reuse** save ~70 ms on mm.
- **Per-pixel dual-emit scan** saves ~14 ms on mm vs naïve two-pass.
- **Stuck-vertex worklist + 64-vertex Kempe chain cap** drop the
  soft post-pass from ~30 ms to ~5 ms on mm.
- **Stamp-based triangle counting** in `compute_triangle_weights` is
  4× faster than the nested-scan it replaced.

### Internal / tests

- Test suite: 330 passing, 3 skipped (count after the removal sweep
  that dropped `balance` / `two_hop` / `spur_free` parametrize
  matrices). Net suite is smaller than 2.0-pre but covers exactly
  the shipped surface.
- New tests added for the v2.0 surface: soft default behavior,
  explicit `soft_extra_edges`, `clean_mask` true/false semantics,
  soft-off fallback, `expand_labels(mode="clean")` p/metric coverage,
  `verbose=True` stage summary, `de_table` user-palette regression
  (segfault fix), removed-kwarg rejection tests.
- Added `.gitignore` entries for `_tmp_*` and `bench_outputs/` so
  per-session scratch and bench output directories stop polluting
  `git status`. Promoted five active benches to `bench/`.
- Legacy `test_files/test_ncolor.py` renamed to
  `_legacy_ncolor_tests.py` so pytest's default `test_*.py` glob
  doesn't auto-collect it from the fixtures directory.

### Migration notes from 1.5.x

The four real 1.5.x kwargs/functions removed in 2.0 are `offset`,
`greedy`, `experimental`, and the standalone `get_lut()` function. See
the **Removed** section above for the per-kwarg rationale. Calling any
of them now raises `TypeError: unexpected keyword argument`.

Two more kwargs (`despur_iters`, `despur_remove_thin`) and the
`expand_spur_free` / `spur_free_max_rounds` aliases were added during
2.0 development but never shipped to PyPI — 1.5.x users won't have
written code against them.

- The output of `ncolor.label(m)` is no longer bit-identical to 1.5.x
  for two reasons:
  1. Default `expand_mode` flipped from plain Voronoi to `"clean"`
     (Voronoi expand + bridge/spur barrier removal).
  2. Default soft-constraint post-pass is on. To recover bit-equivalent
     1.5.x behavior pass:

     ```python
     ncolor.label(m, expand_mode="standard",
                  soft_conn=0, soft_radius=0, clean_mask=True)
     ```

## [1.5.3] and earlier

See `git log` for the pre-2.0 history.
