import numpy as np

from ._engines import _use


def format_labels(labels, clean=False, min_area=9, despur=False,
                  verbose=False, background=None, ignore=False,
                  first_seen=False, _engine=None):
    """Compact labels into background=0, cells 1..N.

    ``clean=True`` splits disjoint components per label and drops
    components below ``min_area``. ``despur=True`` additionally runs
    :func:`delete_spurs_labels` (label-aware C++ despur kernel) as a
    pre-pass to remove spur pixels and 1-voxel-thick interior bridges
    before component splitting.

    ``background`` selects the source value mapped to zero. By default,
    zero is background, or the minimum value if negative.

    ``ignore=True`` preserves source ``0`` as an ignore marker and ``1``
    as background, with cells numbered from 2. Removed components become
    background. An explicit background must be 1 in this mode.

    ``first_seen=True`` numbers compacted labels in input scan order
    instead of the default ascending-source order. ~2× slower; only
    needed if downstream code requires that exact ordering.
    """
    with _use(_engine) as engine:
        labels, n_used, n_removed, disjoint = engine._expand.format_labels(
            labels, first_seen=bool(first_seen), clean=bool(clean),
            min_area=int(min_area), despur=bool(despur),
            background=background, ignore=bool(ignore), report=True)
    if verbose:
        if clean:
            print('Removed', n_removed, 'components with area less than', min_area)
            if disjoint:
                print('Warning - found mask with disjoint label.')
        print('Formatted', n_used - bool(ignore), 'labels')
    # Keep the established default return type and generic-path downcast.
    if not clean and not ignore and background is None:
        return labels
    dtype = np.uint8 if n_used <= 255 else np.uint16 if n_used <= 65535 else np.uint32
    return labels.astype(dtype, copy=False)


def split_labels(labels, wrap=False, _engine=None):
    """Give each separate piece of a label a number of its own.

    :func:`ncolor.label` does this before it colors, so the pieces of one
    label can get different colors, and no table from labels to colors can
    describe the result. Each piece does have one color and one label::

        pieces, source = ncolor.split_labels(labels)
        lut = ncolor.label(pieces, return_lut=True)
        colors = lut[pieces]        # the same image as ncolor.label(labels)
        labels = source[pieces]     # the input again
        lut[source == 7]            # every color label 7 has

    Returns ``pieces``, an int32 image numbered 1..N with background 0, and
    ``source``, the label of each piece by number. The first piece of every
    label comes first, in ascending label order, and further pieces follow.
    ``source[0]`` is 0. It is uint64 for uint64 labels, and int64 for others. Pixels that meet only at a corner are one piece.
    ``wrap=True`` also joins pieces across opposite image edges.
    """
    with _use(_engine) as engine:
        pieces, source = engine._expand.split_labels(labels, wrap=bool(wrap))
    # The engine hands every label over as 64 bits; only uint64 reads them another way.
    return pieces, source.astype(np.uint64) if np.asarray(labels).dtype == np.uint64 else source


def delete_spurs(arr, hole_threshold=5, *, mode="cardinal",
                 threshold=None, max_iter=-1, kind="auto",
                 max_iters=None, remove_thin=False, _engine=None):
    """N-D spur cleanup. Dispatches on input contents:

    * **Binary mask** (max value ≤ 1, or ``bool`` dtype) — fills small
      bg holes, then iteratively prunes pixels whose foreground-
      neighbor count falls below ``threshold``. ``hole_threshold`` /
      ``mode`` / ``threshold`` / ``max_iter`` apply.
    * **Label image** (multiple non-zero values) — runs the label-
      aware variant from ``delete_spurs_labels`` instead: zeros pixels
      whose count of face-adjacent **same-label** neighbors is ≤
      ``threshold`` (default 1). ``max_iters`` (alias ``max_iter``)
      bounds the loop. ``hole_threshold`` and ``mode`` are ignored.
      Returns ``(cleaned_labels, n_removed)`` for parity with the cpp
      binding.

    Pass ``kind='binary'`` or ``kind='labels'`` to force one path.

    ``hole_threshold`` (binary mode, default 5): bg components with
    pixel count ≤ this value get filled into the foreground before
    pruning. Components touching an image boundary are exterior and never
    filled. Pass 0 to skip hole filling entirely.

    ``mode`` (binary mode) — connectivity used by the endpoint check:

    * ``"cardinal"`` (default) — face neighbors only (2·ndim of them).
      Catches pixels sticking out of a flat boundary; matches the
      external-spur rule. Aggressive; fewer iterations to converge.
    * ``"total"`` — full-diagonal (3^ndim − 1 neighbors). Preserves
      diagonally connected features better than face-only connectivity.
      At the default threshold, a straight 1-voxel-wide line in 3D
      still has only two neighbors and is pruned. Lower ``threshold``
      to retain such thin features.

    ``threshold`` — binary mode default is ``None`` → ``ndim`` (pixel
    is a spur if fg-neighbor count is in ``[1, threshold)``); label
    mode default is 1.

    ``max_iter`` (binary) / ``max_iters`` (label) — cap the iterative
    pruning loop. Binary default ``-1`` runs to convergence; label
    default 20 caps at 20 rounds. Explicit ``max_iters=-1`` runs label
    cleanup to convergence; zero performs no removal.

    ``remove_thin`` (label mode only, default ``False``) — also zero
    1-voxel-thick straight interior pixels on every pruning round. A pixel
    qualifies iff it has exactly two same-label full-connectivity
    neighbors that sit at opposite offsets, including N-D diagonals.
    Useful when expand_labels leaves 1-px bridges between cells that would otherwise need many
    iterations of end-peeling to clear.
    """
    with _use(_engine) as engine:
        return engine._expand.remove_spurs(
            arr, kind=kind, mode=mode, hole_threshold=int(hole_threshold),
            threshold=None if threshold is None else int(threshold),
            max_iter=int(max_iter),
            max_iters=None if max_iters is None else int(max_iters),
            remove_thin=bool(remove_thin))
