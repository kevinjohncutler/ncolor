"""Cells one or two pixels wide: they stay, they count as neighbors, and grids of them get four colors."""
import numpy as np
import pytest

import ncolor


def clashes(image, colors, corners=False):
    """Count pairs of pixels in different cells with one color that share a side, or meet at a corner."""
    count = 0
    steps = [(1, 1), (1, -1)] if corners else [tuple(int(a == b) for b in range(image.ndim)) for a in range(image.ndim)]
    for step in steps:
        here = tuple(slice(max(s, 0), n + min(s, 0)) for s, n in zip(step, image.shape))
        there = tuple(slice(max(-s, 0), n + min(-s, 0)) for s, n in zip(step, image.shape))
        a, b = image[here], image[there]
        count += int(((a != b) & (a > 0) & (b > 0) & (colors[here] == colors[there])).sum())
    return count


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('side, width', [(2, 1), (20, 1), (100, 1), (20, 2), (20, 3), (20, 10)])
def test_grid_gets_four_colors(side, width, threads):
    cells = np.arange(1, side * side + 1).reshape(side, side)
    image = np.kron(cells, np.ones((width, width), int))
    colors, n, conflicts = ncolor.Engine(n_threads=threads).label(image, return_n=True, return_conflicts=True)
    assert n == 4 and conflicts == 0
    assert clashes(image, colors) == 0
    assert clashes(image, colors, corners=True) == 0


@pytest.mark.parametrize('expand', [False, True])
def test_thin_cells_that_touch_differ(expand):
    rows = np.repeat(np.arange(1, 41), 30).reshape(40, 30)
    rng = np.random.default_rng(0)
    images = [rows, rows.T]
    for shape in [(60, 60), (14, 15, 16)]:
        for fill in (0.3, 0.7, 1.0):
            single = np.arange(1, np.prod(shape) + 1).reshape(shape)
            images.append(np.where(rng.random(shape) < fill, single, 0))
    for image in images:
        colors, n, conflicts = ncolor.label(image, expand=expand, return_n=True, return_conflicts=True)
        assert conflicts == 0 and n <= 8
        assert np.array_equal(colors > 0, image > 0)
        assert clashes(image, colors) == 0


@pytest.mark.parametrize('p', [1, 2])
def test_clean_expansion_keeps_every_given_pixel(p):
    rng = np.random.default_rng(1)
    for shape in [(50, 40), (12, 13, 14)]:
        image = np.where(rng.random(shape) < 0.2, rng.integers(1, 200, shape), 0)
        grown = ncolor.expand_labels(image, mode='clean', p=p)
        assert np.array_equal(grown[image > 0], image[image > 0])
