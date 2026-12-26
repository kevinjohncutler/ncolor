"""Public ``ncolor.label`` / ``ncolor.connect`` API.

Thin wrappers over the C++ Solver in :mod:`ncolor._backend`.
"""
from __future__ import annotations

from ._engines import _use


def _get_solver():
    """The process-wide ``Solver``.

    The engine bound to the calling thread, which is the one that ran
    that thread's last call, so tests and benchmarks can read its
    accessors (stage timings, last LUT, soft pairs) afterwards.
    """
    from ._engines import _last_used
    return _last_used()._solver


def label(lab, n=4, conn=1, max_depth=30, expand=True,
          return_n=False, return_lut=False, verbose=False,
          check_conflicts=False, return_conflicts=False, format_input=True,
          out=None, p=2, wrap=False, first_seen=False,
          weight_objective=0, de_table=None, weight_mode="min",
          extra_edges=None, connect_radius=1,
          min_contact=1, expand_mode="clean",
          soft_extra_edges=None, soft_conn=2, soft_radius=2,
          clean_mask=False, expand_axes=None, expand_exclude_axes=None,
          split=True, _engine=None, _prepared=None):
    """4-color graph coloring of a label image.

    Returns a uint8 image where every foreground pixel of ``lab`` has
    been assigned a color in ``1..n`` such that adjacent cells receive
    different colors. Background after label conversion and normalization
    stays 0. A negative minimum becomes background; floating labels are
    truncated to integers before background detection.

    Default behavior (call with no kwargs beyond ``lab``):
        4-color, 4-connectivity (face-only), ``clean`` Voronoi expand
        with L2 metric, auto-soft constraint post-pass at
        ``conn=2 r=2``, and output that preserves the input fg/bg
        pattern exactly. These defaults match ncolor 1.x and reliably
        4-color the reference logo / synth / mm fixtures.

    Pass ``out=`` (uint8 array, exact shape) to reuse an output buffer
    across calls.

    ``split=True`` (default) colors the separate pieces of a label as
    separate cells, so the pieces of one label can get different colors.
    With connected cells, a 2D image can be colored with four colors; a
    label in several pieces can touch any number of others and need more.
    Pixels that meet only at a corner are one piece. ``split=False`` gives
    every label a single color, for example to follow cells through a movie.
    Labels also stay whole with ``return_lut``, ``extra_edges``, and
    ``soft_extra_edges``, which refer to cells by label. To have the colors
    of the pieces as a table, see :func:`ncolor.split_labels`.

    ``n`` is the color target, from 1 through 255. A graph that needs more
    gets more, up to the output dtype's limit of 255, unless ``max_depth``
    is 1. Check ``return_conflicts=True`` or use ``check_conflicts=True`` to
    detect a coloring that is not valid.

    ``conn`` is the connectivity for the *hard* adjacency graph:
        conn=1: face-only (4-conn in 2D, 6-conn in 3D)
        conn=2: face + edge (8-conn in 2D, 18-conn in 3D)
        conn=3: face + edge + corner (only meaningful in 3D+, 26-conn)

    ``connect_radius`` widens the neighbor offset window (Chebyshev
    distance) beyond r=1. ``r=2`` catches near-adjacent cells through
    1-pixel gaps. Combined with ``conn=2``, this picks up diagonal
    leak adjacencies. Larger r→ more edges → harder picker problem.

    ``expand_mode`` selects the Voronoi-expand kernel:
        "clean" (default) — ND Lp Voronoi + antipodal-bridge test +
            despur peel-back cascade in one fused pass. Internally
            zeros bridge/stub pixels as graph barriers (these don't
            appear in the final output unless ``clean_mask=True``).
        "standard" — plain Lp Voronoi sweep without bridge/despur
            cleanup. Faster but graphs may contain K_5 obstructions
            at thin-cell convergences; included primarily for
            comparison / diagnostic use.

    ``expand_axes`` lists the axes labels grow along, and
    ``expand_exclude_axes`` the axes they do not; give one or the other,
    as an int or a sequence of ints. Negative numbers count from the last
    axis, and the default is every axis. Each slice along the axes left
    out is expanded (and cleaned) on its own, as in
    :func:`ncolor.expand_labels`. For a movie with time first, or a stack
    with widely spaced planes, ``expand_exclude_axes=0`` keeps labels from
    growing into other frames. This limits only the growth: cells that
    meet across frames still count as neighbors and get different colors.

    ``p`` selects the Voronoi expand metric:
        p=1: Saito-Toriwaki separable sweep (Manhattan)
        p=2: Felzenszwalb parabolic envelope (Euclidean²; default)
    L2 places Voronoi boundaries that avoid K_5 obstructions on
    dense-cell data (e.g. microscopy segmentations); L1 is ~1.5× faster
    on the envelope step but can leave thin-cell convergences that
    force n=5. Both produce valid colorings.

    ``min_contact`` filters edges in the hard graph by their boundary
    pixel-pair count. When ``connect_radius>1``, r=2-only edges (1-pixel
    leaks across bg gaps) typically have ~2-pixel contact while
    legitimate r=1 face-adjacent pairs have ~44. Setting ``min_contact=4``
    drops the spurious leaks, restoring 4-colorability on data where
    they create Mycielski-like obstructions. Default 1 keeps everything.

    ``extra_edges`` adds *hard* adjacency edges between specific
    cell pairs beyond the geometric graph. ``(E, 2) int32`` array,
    1-indexed by cell label. Use case: forcing specific cells to be
    differently colored regardless of whether they touch geometrically.
    With boundary weighting enabled, explicit edges receive unit weight.

    ``soft_conn`` / ``soft_radius`` enable an auto-built soft-constraint
    post-pass (default ``2`` / ``2``, on). After the hard 4-coloring,
    a local search recolors vertices (without breaking the hard graph)
    to minimize the number of edges in the soft ``(soft_conn,
    soft_radius)`` kernel whose endpoints share a color. The auto-build
    scans the image *once* via a fused dual-emit kernel that emits both
    hard and delta-soft pairs in one pixel walk. Set either to 0 to
    disable. Use case: catch edges that would create K_5 obstructions
    as hard constraints, but should still be discouraged from sharing
    a color when possible.

    ``soft_extra_edges`` is the explicit alternative to ``soft_conn`` /
    ``soft_radius``: pass a ``(E, 2)`` int32 array of 1-indexed cell pair
    IDs to use directly as soft constraints. When set, the auto-build
    path is bypassed.

    ``clean_mask``:
        False (default) — apply the color LUT to the *original*
            foreground labels, so cells in the input mask always
            retain their color in the output even when the clean
            expand zeroed them internally as graph barriers. Output
            fg/bg pattern exactly matches input.
        True — apply the LUT to the post-expand buffer instead, so
            the clean expand's barrier zeros surface in the output
            too. Useful as a "clean + label" combined operation when
            the barrier-removed mask is also wanted downstream.

    ``verbose=True`` prints a one-line stage-breakdown summary
    (shape, n_used, residual soft violations, total ms, per-stage
    timings) to stderr after the call. Useful for "why is this slow?"
    debugging.

    ``wrap=True`` treats the image as a torus: opposite edges are
    treated as adjacent. Useful when the cells of interest are crammed
    near the image borders (tight crops); the wrap-around adjacency
    adds constraint pressure on perimeter cells. For interior-clustered
    inputs it can over-constrain the graph, and for non-periodic data
    it bakes in a false adjacency. Runtime cost: ~5-15% extra in 2D,
    ~15-35% in 3D.

    ``first_seen=True`` numbers cells in raster-scan first-encounter
    order (matching ``fastremap.renumber`` from the pre-cpp pipeline)
    instead of the default ascending-source-ID order. Affects which
    cell is visited first by the BFS, so it shifts the coloring even
    though both orderings produce valid 4-colorings. Useful for
    bit-reproducing colorings from the legacy Python implementation.

    ``weight_objective`` enables boundary-weighted color selection.
    The BFS uses Σ_v w(u,v) × ΔE(c, color(v)) as a soft objective and
    picks colors that maximize or minimize this score.

      0 / "off"            (default) → ignore weights, behave as before
      +1 / "max" / "sharp"           → maximize Σ w × ΔE on heavy edges
      -1 / "min" / "soft"            → minimize Σ w × ΔE

    ``weight_mode`` selects the per-pair reducer that defines w. All
    reducers operate on (d_i + d_j) at boundary pixels, where d is the
    EDT distance from expand_labels. All have ~zero overhead — computed
    in the same parallel scan as find_pairs.

      "min"      (default) w = 1 / (1 + min(d_i+d_j))
                           closest physical approach. Corner-kiss and long
                           seam are indistinguishable (both have min=0).
      "mean"     w = 1 / (1 + mean(d_i+d_j))
                           average separation along the boundary. Penalizes
                           pairs whose Voronoi seam is mostly far from cells.
      "max"      w = 1 / (1 + max(d_i+d_j))
                           farthest point. Only pairs with everywhere-close
                           contact get high weight.
      "count"    w = boundary pixel-pair count
                           pure length, no distance info.
      "harmonic" w = Σ 1 / (1 + d_i + d_j)
                           combines length AND closeness in one number.
      "mean_inv" w = (Σ 1 / (1 + d_i + d_j)) / boundary_count
                           length-normalized harmonic. Removes the long-
                           boundary bias of plain harmonic so peripheral
                           cells (with much Voronoi-extended seam) aren't
                           penalized; per-pixel inverse-distance only.

    ``de_table`` lets you override the default viridis-ΔE palette table;
    pass an ``(n+1) × (n+1)`` float array.

    """
    # A GeoDataFrame / GeoSeries / Shapely geometry would otherwise
    # become an object array and fail deep in the dtype dispatch.
    if hasattr(lab, "__geo_interface__") or (
            hasattr(lab, "geometry") and hasattr(lab, "crs")):
        raise TypeError(
            "ncolor.label colors a raster label image; for vector features "
            "(GeoDataFrame / GeoSeries / GeoJSON) use ncolor.geo.label().")

    # The engine is held for the call and the accessor reads that follow,
    # since those report on its most recent call.
    with _use(_engine) as engine:
        solver = engine._solver
        out, n_used = solver.label(
            lab, n_colors=int(n), max_depth=int(max_depth),
            conn=int(conn), p=int(p), format_input=bool(format_input),
            expand=bool(expand), out=out, wrap=bool(wrap),
            first_seen=bool(first_seen),
            weight_objective=weight_objective, de_table=de_table,
            weight_mode=weight_mode, extra_edges=extra_edges,
            connect_radius=int(connect_radius),
            min_contact=int(min_contact), expand_mode=str(expand_mode),
            soft_extra_edges=soft_extra_edges, soft_conn=int(soft_conn),
            soft_radius=int(soft_radius), clean_mask=bool(clean_mask),
            expand_axes=expand_axes, expand_exclude_axes=expand_exclude_axes,
            split=bool(split) and not return_lut, capture_stages=bool(verbose), _prepared=_prepared)
        if _prepared is not None:
            return _prepared
        stages = solver.get_last_stages() if verbose else ()
        sv = solver.get_last_n_soft_violations() if verbose else 0.0
        lut = solver.get_last_lut() if return_lut or verbose else None
        conflicts = (solver.get_last_n_conflicts()
                     if (check_conflicts or return_conflicts) else 0)

    if verbose:
        # Stage-level diagnostic summary, from the timings the cpp solver
        # captured via capture_stages: a one-line shape + stage breakdown
        # on stderr.
        import sys as _sys
        total = sum(ms for _, ms in stages) if stages else 0.0
        _shape = "x".join(str(s) for s in out.shape)
        head = (f"[ncolor.label] ({_shape}, {len(lut) - 1} cells)  n_used={n_used}"
                f"  sv={int(sv)}  total={total:.1f} ms")
        breakdown = "  ".join(f"{name}={ms:.1f}" for name, ms in stages)
        _sys.stderr.write(head + "\n               " + breakdown + "\n")

    if return_lut or check_conflicts or return_conflicts:
        if check_conflicts and conflicts:
            raise ValueError(
                f"Coloring conflict detected: {conflicts} adjacent pairs share a color.")
        if return_lut:
            if return_n and return_conflicts:
                return lut, int(n_used), conflicts
            if return_n:
                return lut, int(n_used)
            if return_conflicts:
                return lut, conflicts
            return lut
        if return_n and return_conflicts:
            return out, int(n_used), conflicts
        if return_n:
            return out, int(n_used)
        if return_conflicts:
            return out, conflicts
        return out

    if return_n:
        return out, int(n_used)
    return out


def connect(img, conn=1, _engine=None):
    """Find adjacent label pairs in a label image.

    Returns an ``(M, 2)`` int array of unique (lo, hi) label pairs, in
    terms of the input's own label values. Raises ``OverflowError`` if a
    label does not fit int32; compact such inputs with
    :func:`ncolor.format_labels` first (the pairs would otherwise refer
    to renumbered labels).
    """
    with _use(_engine) as engine:
        return engine._solver.connect(img, conn=int(conn))


def connected_components(mask, conn=None, _engine=None):
    """N-D connected-components labeling. Foreground = ``mask != 0``.

    Large arrays use parallel slabs with boundary merging; small arrays
    stay serial. Component IDs follow first appearance in raster order.
    Use :meth:`Engine.connected_components` to choose a worker budget.

    Returns a tuple ``(labels, n_components)``: ``labels`` is an int32
    array of the same shape as ``mask`` with dense 1..N component IDs
    (0 = bg); ``n_components`` is the number of components found.

    ``conn`` selects the connectivity (1 = face-only, ndim = full
    diagonal). The default uses 2 in two or more dimensions and 1 for
    a one-dimensional input.

    Drop-in replacement for ``skimage.measure.label`` for callers that
    only need the labeled array, without the scikit-image dep.
    """
    with _use(_engine) as engine:
        return engine._expand.connected_components(
            mask, conn=None if conn is None else int(conn))


def regionprops(labels, n_labels=0, _engine=None):
    """Region properties for a dense int32 1..N labeled image.

    Returns ``dict`` with vectorized numpy arrays:
        ``area`` (n_labels,):           int64 pixel counts
        ``bbox_min`` (n_labels, ndim):  int64 inclusive lower bounds
        ``bbox_max`` (n_labels, ndim):  int64 exclusive upper bounds
        ``centroid`` (n_labels, ndim):  float64 centroids
    Pass ``n_labels=0`` (default) to auto-detect from ``labels.max()``.

    Drop-in for the common subset of ``skimage.measure.regionprops``;
    returns vectorized arrays instead of per-region Python objects.

    The scan runs on the engine's workers; results do not depend on the
    worker count. Use :meth:`Engine.regionprops` to choose a budget.
    Each worker accumulates into its own table, so a scratch budget of
    64 MiB caps how many run: in 2D that is eight workers up to about
    150k labels, falling to one beyond about 600k.
    """
    with _use(_engine) as engine:
        return engine._expand.regionprops(labels, int(n_labels))



def color_graph(edges, n_vertices=None, n=4, soft_edges=None, max_depth=30,
                return_n=False, check_conflicts=False, return_conflicts=False,
                _engine=None):
    """Color an abstract graph given its edge list.

    The same picker :func:`ncolor.label` runs on the pixel-adjacency
    graph, decoupled from any image. Use it when the adjacency comes
    from somewhere other than a raster: polygon topology (see
    :func:`ncolor.geo.label`), a mesh, a region-adjacency graph built
    by another library.

    Parameters
    ----------
    edges : (M, 2) array_like of int
        **0-indexed** vertex pairs. Duplicate, reversed-duplicate,
        self- and out-of-range pairs are dropped, so a symmetric edge
        list is accepted as-is.
    n_vertices : int, optional
        Number of vertices. Defaults to ``edges.max() + 1``, which
        silently drops trailing isolated vertices, so pass it explicitly
        when the count matters.
    n : int
        Color target, from 1 through 255. A graph that needs more colors
        gets more. Read the actual count with ``return_n=True``.
    soft_edges : (E, 2) array_like of int, optional
        Pairs that *should* differ in color but do not constrain the
        hard coloring. A local-search post-pass minimizes how many of
        them end up sharing a color.
    max_depth : int
        1 allows no more colors than ``n``, or than a clique in the graph
        needs, so a graph that needs more comes back with conflicts. Any
        larger value allows as many colors as necessary, up to 255.

    Returns
    -------
    colors : (n_vertices,) uint8 ndarray
        Color of each vertex, in ``1..n_used``. Isolated vertices get 1.

    Examples
    --------
    >>> import ncolor
    >>> colors = ncolor.color_graph([[0, 1], [1, 2], [2, 0]], n_vertices=3)
    >>> len(set(colors.tolist()))          # a triangle needs three
    3
    """
    with _use(_engine) as engine:
        solver = engine._solver
        colors, n_used = solver.color_graph(
            edges, None if n_vertices is None else int(n_vertices),
            n_colors=int(n), max_depth=int(max_depth), soft_edges=soft_edges)
        conflicts = (solver.get_last_n_conflicts()
                     if (check_conflicts or return_conflicts) else 0)
    if check_conflicts and conflicts:
        raise ValueError(
            f"Coloring conflict detected: {conflicts} adjacent pairs share a color.")
    if return_n and return_conflicts:
        return colors, int(n_used), conflicts
    if return_n:
        return colors, int(n_used)
    if return_conflicts:
        return colors, conflicts
    return colors
