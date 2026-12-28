# The C++ engine

The engine is header-only C++17 with no dependency beyond the standard
library. All behavior is in the headers: option defaults, checks, and
every pipeline stage. Two thin files wrap it.

| file | interface |
|---|---|
| `engine.hpp` | the classes `Solver` and `ExpandEngine`, for C++ |
| `ncolor_c.h`, `ncolor_c.cpp` | C, for any language that can call C. `js/build.sh` compiles this to WebAssembly |
| `binding.cpp` | the pybind11 module `ncolor._backend._impl` |

A new option goes into the engine's option struct, then gets one line in
each of the two wrappers. `tests/test_interfaces.py` holds the interfaces
to identical output.

## Using it without Python

```bash
cd cpp
c++ -std=c++17 -O3 -pthread -march=native -I. example_standalone.cpp -o example_standalone
./example_standalone
```

[`example_standalone.cpp`](example_standalone.cpp) labels the blobs of a
mask and colors them. [`ncolor.hpp`](ncolor.hpp) includes the kernels
without the engine classes; pick individual headers if you only need one.

For C or a foreign-function interface, build a shared library:

```bash
c++ -std=c++17 -O3 -pthread -shared -fPIC -I. ncolor_c.cpp -o libncolor.so
```

The pieces, in pipeline order:

| header | what it does |
|---|---|
| `threadpool.h`, `dispatch.hpp` | persistent fork-join pool with a wait-on-address idle path; atomic work-stealing chunk dispatch |
| `cc_label.hpp` | N-D connected-components labeling |
| `label_runs.hpp` | Number labels 1..N and the separate pieces of each |
| `format_labels.hpp` | compact labels to `1..N`; range-checked casts from any integer or float type |
| `expand.hpp`, `expand_lp.hpp`, `chamfer.hpp` | N-D L1 / L2 Voronoi expansion (Saito-Toriwaki and Felzenszwalb sweeps) with NEON / SSE / AVX2 inner loops |
| `expand_clean.hpp` | the same expansion fused with bridge and stub removal (the `"clean"` mode) |
| `axes.hpp` | limits expansion to chosen axes: each slice along the others is expanded on its own |
| `connect.hpp` | the `find_pairs` adjacency scan, hard and soft kernels in one pass |
| `color.hpp` | CSR construction, BFS / greedy coloring, repair, conflict check |
| `picker.hpp` | the coloring picker that `label` and `color_graph` run: a greedy pass, then one color less at a time by a few independent searches (`evict.hpp`), down to a lower bound (`clique_lb.hpp`) or a proof that no fewer will do (`too_few.hpp`) |
| `soft_color.hpp` | after the hard coloring: keep cells that meet at a corner apart, then a soft-constraint local search |
| `blocks.hpp` | runs both on a large graph in blocks of neighboring cells, many at once, and joins the blocks |
| `recolor.hpp` | carries an earlier coloring over to a changed graph, for time series and simulations |
| `delete_spurs.hpp`, `delete_spurs_labels.hpp`, `fast_despur.hpp` | spur and thin-bridge removal |
| `geometry.hpp`, `intrinsics.hpp` | Graph adjacency helpers; portable bit intrinsics |

Design notes, benchmarks and the reasoning behind the kernels are in
[ARCHITECTURE.md](../ARCHITECTURE.md) at the repository root.

## Building the Python extension

`pip install -e .` from the repository root, or `python setup.py
build_ext --inplace` for an in-place build. Environment variables the
build honors:

| variable | effect |
|---|---|
| `NCOLOR_MARCH_NATIVE=0` | drop `-march=native` (on by default for source builds) |
| `NCOLOR_MARCH=x86-64-v2` | explicit `-march` when native is off; the x86_64 wheels use this |
| `NCOLOR_USE_CLANG_CL=1` | Windows: compile with clang-cl instead of cl.exe (needs LLVM on `PATH`) |
| `NCOLOR_NO_CALIBRATE=1` | skip the post-build SMT calibration (CI, cross builds) |

A build needs `pybind11` and a C++17 compiler; the resulting module is
loaded by `src/ncolor/_backend/__init__.py`, which also handles the
network-mounted-source case described in ARCHITECTURE.md.
