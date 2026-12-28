"""Large graphs are colored in blocks (cpp/blocks.hpp).

What that must not change: touching cells differ, no more colors are used than
before, and neither the thread count nor the numbering of the cells decides
whether it works. Graphs too small for two blocks are colored whole.
"""
import numpy as np
import pytest

import ncolor

from images import scatter

BLOCK_CELLS = 30000     # as in cpp/blocks.hpp


def lattice(shape, steps):
    """Pairs of points of a grid that are one of ``steps`` apart."""
    number = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    pairs = []
    for step in steps:
        a = number[tuple(slice(max(0, -s), n - max(0, s)) for s, n in zip(step, shape))]
        b = number[tuple(slice(max(0, s), n - max(0, -s)) for s, n in zip(step, shape))]
        pairs.append(np.stack([a.ravel(), b.ravel()], 1))
    return np.concatenate(pairs)


def triangles(side):
    """A sheet of cells with six neighbors each, and the near pairs beyond them."""
    return lattice((side, side), [(0, 1), (1, 0), (1, 1)]), lattice((side, side), [(1, -1), (1, 2), (2, 1)])


def clashes(colors, pairs):
    return int(np.count_nonzero(colors[pairs[:, 0]] == colors[pairs[:, 1]]))


def shuffled(pairs, n, seed=0):
    return np.random.default_rng(seed).permutation(n).astype(np.int32)[pairs]


@pytest.mark.parametrize('n_colors', [4, 5, 6])
@pytest.mark.parametrize('shuffle', [False, True])
def test_large_sheet(n_colors, shuffle):
    side = 330
    hard, soft = triangles(side)
    if shuffle:
        hard, soft = shuffled(hard, side * side), shuffled(soft, side * side)
    plain, used = ncolor.color_graph(hard, side * side, n=n_colors, return_n=True)
    assert used == plain.max() <= n_colors and plain.min() == 1
    assert clashes(plain, hard) == 0
    colors, used = ncolor.color_graph(hard, side * side, n=n_colors, soft_edges=soft, return_n=True)
    assert used == colors.max() <= n_colors and colors.min() == 1
    assert clashes(colors, hard) == 0
    assert clashes(colors, soft) < clashes(plain, soft)


@pytest.mark.parametrize('shuffle', [False, True])
def test_threads_do_not_matter(shuffle):
    side = 330
    hard, soft = triangles(side)
    if shuffle:
        hard, soft = shuffled(hard, side * side), shuffled(soft, side * side)
    results = [ncolor.Engine(n_threads=t).color_graph(hard, side * side, soft_edges=soft) for t in (1, 2, 5, 8)]
    for other in results[1:]:
        np.testing.assert_array_equal(results[0], other)


@pytest.mark.parametrize('shape', [(260, 260), (700, 700), (45, 45, 45)])
def test_corners_stay_apart(shape):
    """Four colors keep apart both the cells of a grid that share a side and those that
    meet at a corner. Every block finds such a pattern, and they have to go together."""
    axes = np.eye(len(shape), dtype=int)
    hard = lattice(shape, [tuple(a) for a in axes])
    corners = lattice(shape, [tuple(a + s * b) for i, a in enumerate(axes) for b in axes[i + 1:] for s in (1, -1)])
    n = int(np.prod(shape))
    colors = ncolor.color_graph(hard, n, soft_edges=corners)
    assert colors.max() == 4
    assert clashes(colors, hard) == clashes(colors, corners) == 0


@pytest.mark.parametrize('shuffle', [False, True])
def test_order_of_the_edges_does_not_matter(shuffle):
    side = 300
    hard, soft = triangles(side)
    if shuffle:
        hard, soft = shuffled(hard, side * side), shuffled(soft, side * side)
    rng = np.random.default_rng(1)
    np.testing.assert_array_equal(
        ncolor.color_graph(hard, side * side, soft_edges=soft),
        ncolor.color_graph(rng.permutation(hard)[:, ::-1], side * side, soft_edges=rng.permutation(soft)))


def test_scattered_pixels():
    """Pixels that nearly touch form no connected graph, and are in random order here.
    Few of them share a color all the same: about 1 pair in 39 when colored whole."""
    image = scatter((1000, 1000), 0.15, 1)
    pairs = lattice(image.shape, [(0, 1), (1, 0), (1, 1), (1, -1)])
    pairs = pairs[(image.ravel()[pairs] > 0).all(axis=1)]
    colored = ncolor.label(image)
    for threads in (1, 3):
        np.testing.assert_array_equal(colored, ncolor.Engine(n_threads=threads).label(image))
    same = clashes(colored.ravel(), pairs)
    assert 30 * same < len(pairs), (same, len(pairs))


def test_volume_that_needs_more_colors():
    """All 26 neighbors differ, which takes eight colors, not the four asked for."""
    shape = (42, 42, 42)
    steps = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
    pairs = lattice(shape, steps)
    n = int(np.prod(shape))
    assert n >= 2 * BLOCK_CELLS
    colors = ncolor.color_graph(pairs, n)
    assert clashes(colors, pairs) == 0
    assert colors.max() == 8


def test_graph_without_blocks():
    """Edges between any two vertices leave nothing local to cut along."""
    rng = np.random.default_rng(3)
    n = 2 * BLOCK_CELLS + 7
    pairs = rng.integers(0, n, (2 * n, 2), dtype=np.int32)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    colors = ncolor.color_graph(pairs, n)
    assert clashes(colors, pairs) == 0
    assert colors.max() <= 5


def test_odd_shapes():
    n = 3 * BLOCK_CELLS + 1
    assert (ncolor.color_graph(np.empty((0, 2), np.int32), n) == 1).all()
    chain = np.stack([np.arange(n - 1), np.arange(1, n)], 1).astype(np.int32)
    ring = np.concatenate([chain, [[n - 1, 0]]]).astype(np.int32)
    star = np.stack([np.zeros(n - 1), np.arange(1, n)], 1).astype(np.int32)
    for pairs, n_colors, most in ((chain, 2, 2), (ring, 2, 3), (ring, 3, 3), (star, 2, 2)):
        for given in (pairs, shuffled(pairs, n)):
            colors = ncolor.color_graph(given, n, n=n_colors)
            assert clashes(colors, given) == 0
            assert colors.max() <= most


def test_one_try_only_keeps_the_limit():
    """max_depth=1 allows no more colors than asked for, conflicts or not."""
    side = 260
    hard, soft = triangles(side)
    for near in (None, soft):
        colors, conflicts = ncolor.color_graph(hard, side * side, n=2, max_depth=1, soft_edges=near, return_conflicts=True)
        assert colors.max() <= 3                # a triangle is a clique of three
        assert conflicts == clashes(colors, hard)


def bricks(rows, columns, size=3):
    """Cells of ``size`` by ``size`` pixels, every other row moved by one pixel."""
    y, x = np.mgrid[:rows * size, :columns * size]
    row = y // size
    return (row * (columns + 1) + (x + row % 2) // size + 1).astype(np.int32)


def test_label_image_of_many_small_cells():
    image = bricks(280, 280)
    assert image.max() > 2 * BLOCK_CELLS
    colored, n = ncolor.label(image, return_n=True)
    assert n == colored.max() == 4 and colored.min() == 1
    for a, b, c, d in ((image[1:], image[:-1], colored[1:], colored[:-1]),
                       (image[:, 1:], image[:, :-1], colored[:, 1:], colored[:, :-1])):
        assert ((a == b) == (c == d)).all()
    np.testing.assert_array_equal(colored, ncolor.prepare_labels(image).color())
    np.testing.assert_array_equal(colored, ncolor.Engine(n_threads=1).label(image))


def test_an_engine_forgets_the_last_graph():
    """The blocks of a large graph have no say in the next one."""
    small = bricks(12, 12)
    expected = ncolor.Engine(n_threads=2).label(small)
    engine = ncolor.Engine(n_threads=2)
    hard, soft = triangles(260)
    engine.color_graph(hard, 260 * 260)
    np.testing.assert_array_equal(engine.label(small), expected)
    engine.color_graph(hard, 260 * 260, soft_edges=soft)
    np.testing.assert_array_equal(engine.label(small, weight_objective=1), ncolor.label(small, weight_objective=1))
