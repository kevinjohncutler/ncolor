"""Label images for the tests.

``cells`` and ``scatter`` give every cell one connected piece and a label of
its own. Labels in several pieces come only from the two ways they arise in
practice: separate cells that were given the same label (``share_labels``),
and a cell with a gap through it (``cut``).
"""
import numpy as np

import ncolor


def whole(image):
    """Keep the largest piece of each label, and number the labels 1, 2, ... in order."""
    pieces, source = ncolor.split_labels(image)
    size = np.bincount(pieces.ravel(), minlength=len(source))
    order = np.lexsort((-size, source))
    kept = order[np.unique(source[order], return_index=True)[1]]
    kept = kept[source[kept] > 0]
    table = np.zeros(len(source), np.int32)
    table[kept] = np.arange(1, len(kept) + 1)
    return table[pieces]


def cells(shape, count, radius, seed=0):
    """Round cells that share a flat border where they meet.

    A pixel goes to the cell it is deepest inside of, so no cell covers
    another. Radii are drawn from the range ``radius``.
    """
    rng = np.random.default_rng(seed)
    image, best = np.zeros(shape, np.int32), np.zeros(shape)
    extent = np.array(shape)
    centers = rng.uniform(-0.5, extent - 0.5, (count, len(shape)))
    for label, (center, r) in enumerate(zip(centers, rng.uniform(*radius, count)), 1):
        lo = np.maximum(np.ceil(center - r), 0).astype(int)
        hi = np.minimum(np.floor(center + r) + 1, extent).astype(int)
        at = tuple(map(slice, lo, hi))
        depth = r * r - sum((axis - c) ** 2 for axis, c in zip(np.ogrid[at], center))
        inside = depth > best[at]
        image[at][inside], best[at][inside] = label, depth[inside]
    return whole(image)         # the tip of a thin cell can come off when drawn in pixels


def scatter(shape, density, seed=0):
    """Cells of one pixel at random places, numbered in random order."""
    rng = np.random.default_rng(seed)
    image = np.zeros(shape, np.int32)
    at = np.flatnonzero(rng.random(shape) < density)
    image.flat[at] = rng.permutation(len(at)) + 1
    return image


def share_labels(image, labels, seed=0):
    """Give separate cells the same label, until about ``labels`` are left.

    Cells that touch, even at a corner, never share one, so the cells of
    ``image`` are exactly the pieces of the result.
    """
    rng = np.random.default_rng(seed)
    count = int(image.max(initial=0))
    touching = [set() for _ in range(count + 1)]
    for a, b in ncolor.connect(image, conn=image.ndim):
        touching[a].add(b)
        touching[b].add(a)
    table = np.zeros(count + 1, np.int32)
    for cell in rng.permutation(count) + 1:
        taken = {table[other] for other in touching[cell]}
        free = [label for label in range(1, labels + 1) if label not in taken]
        table[cell] = rng.choice(free) if free else max(labels, table.max()) + 1
    return table[image]


def cut(image, count, seed=0):
    """Clear a one-pixel gap through the middle of ``count`` large cells."""
    rng = np.random.default_rng(seed)
    out = image.copy()
    size = np.bincount(image.ravel())
    large = np.flatnonzero(size >= np.median(size[1:]))
    for label in rng.choice(large[large > 0], count, replace=False):
        at = np.nonzero(image == label)
        axis = int(np.argmax([np.ptp(a) for a in at]))
        middle = at[axis] == (at[axis].min() + at[axis].max()) // 2
        out[tuple(a[middle] for a in at)] = 0
    return out
