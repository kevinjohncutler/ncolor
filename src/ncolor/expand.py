"""Public ``ncolor.expand_labels`` API.

Thin wrapper over the C++ ExpandEngine in :mod:`ncolor._backend`.
"""
from __future__ import annotations

from ._engines import _use


def expand_labels(label_image, p: int = 2, *, metric: str | None = None,
                  wrap: bool = False, mode: str = "standard",
                  axes=None, exclude_axes=None, _engine=None):
    """Label expansion across background pixels.

    Two expansion algorithms are available, selected by ``mode``:

    * ``"standard"`` (default): Voronoi expansion under the L_p metric.
      ``p=2`` uses the Felzenszwalb-Huttenlocher parabolic envelope
      (any ndim, default). ``p=1`` uses the Saito-Toriwaki separable
      sweep (Manhattan distance, ~5× faster on 2D, slightly different
      boundary placement at ties). ``metric='l1'``/``'l2'`` are legacy
      aliases for ``p=1``/``p=2``. ``wrap=True`` makes the expansion
      toroidal: opposite image edges are treated as adjacent, so a
      seed near one edge competes for territory with seeds near the
      opposite edge. ~1.1× cost for L1, ~1.4-1.6× for L2.
    * ``"clean"``: N-D Lp expansion with a bridge/stub cleanup after
      each swept subspace of at least two non-singleton axes. Removed
      pixels remain background barriers through later sweeps. Both the
      expansion and cleanup honor ``wrap=True``. Singleton axes do not
      affect the result.

    ``axes`` lists the axes to grow along, and ``exclude_axes`` the axes
    to leave out; give one or the other. Both take an int or a sequence
    of ints, and negative numbers count from the last axis. Every slice
    along the axes left out is expanded, and in ``"clean"`` mode cleaned,
    on its own, so the result equals stacking the expansions of the
    slices. For a movie with time first, ``exclude_axes=0`` grows labels
    within each frame and never from one frame into another. A slice
    without any label stays background. The default grows along every
    axis, and leaving out every axis returns the labels unchanged.

    Accepts any integer, bool or float label array; the cast to the
    engine's int32 runs in parallel inside the call. Labels are kept as
    they are, so an input holding a value outside the int32 range raises
    ``OverflowError`` instead of being renumbered; compact it with
    :func:`ncolor.format_labels` first.
    """
    if metric is not None:
        if metric == "l2":
            p = 2
        elif metric == "l1":
            p = 1
        else:
            raise ValueError(
                f"Unknown metric: {metric!r} (use 'l1' or 'l2')")

    with _use(_engine) as eng:
        return eng._expand.expand_labels(
            label_image, p=int(p), wrap=bool(wrap), mode=mode,
            axes=axes, exclude_axes=exclude_axes)
