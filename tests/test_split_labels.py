"""Separate pieces of one label are separate cells."""
import numpy as np
import pytest

import ncolor
from images import cells, cut, scatter, share_labels

ENGINES = [ncolor.Engine(t) for t in (1, 4)]


def n_colors(image, label, colors):
    return len(np.unique(colors[image == label]))


@pytest.mark.parametrize("shape, count, radius", [((512, 512), 900, (4, 12)), ((80, 90), 200, (1, 5)), ((24, 25, 26), 150, (2, 6)),
                                                  ((1, 40), 12, (1, 4)), ((6, 9, 10, 11), 80, (1, 4))], ids=str)
@pytest.mark.parametrize("seed", range(2))
def test_only_the_changes_make_splits(shape, count, radius, seed):
    """Every split label in these tests is there on purpose."""
    separate = cells(shape, count, radius, seed)
    n = int(separate.max())
    np.testing.assert_array_equal(reference(separate, False), separate)
    np.testing.assert_array_equal(np.unique(separate), np.arange(n + 1))
    shared = share_labels(separate, n // 4, seed)
    assert len(np.unique(shared)) - 1 < n
    assert reference(ncolor.format_labels(shared).astype(int), False).max() == n
    gaps = cut(separate, min(5, n // 2), seed)
    assert reference(ncolor.format_labels(gaps).astype(int), False).max() > len(np.unique(gaps)) - 1
    spots = scatter(shape, 0.3, seed)
    assert np.count_nonzero(spots) == spots.max() == len(np.unique(spots)) - 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("seed", range(4))
def test_split_labels_take_four_colors(engine, seed):
    separate = cells((512, 512), 900, (4, 12), seed)
    shared = share_labels(separate, 100, seed)
    assert engine.label(shared, split=False, return_n=True)[1] > 4
    for image in (separate, shared, cut(separate, 60, seed), cut(shared, 20, seed)):
        colors, n, conflicts = engine.label(image, return_n=True, return_conflicts=True)
        assert n == 4 and conflicts == 0
        np.testing.assert_array_equal(colors > 0, image > 0)


@pytest.mark.parametrize("engine", ENGINES)
def test_five_labels_that_all_touch(engine):
    # Three sectors inside a ring, all touching, make four. Label 5 touches the
    # sectors from the center and the ring from outside, in two pieces.
    y, x = np.mgrid[-30:31, -30:31]
    r, sector = np.hypot(x, y), ((np.arctan2(y, x) / (2 * np.pi) + 1) * 3).astype(int) % 3
    image = np.select([r < 6, r < 18, r < 25], [5, sector + 2, 1], 5)
    assert len(ncolor.connect(image)) == 10
    assert engine.label(image, split=False, return_n=True)[1] == 5
    _, n, conflicts = engine.label(image, return_n=True, return_conflicts=True)
    assert n == 4 and conflicts == 0


@pytest.mark.parametrize("shape, count, radius", [((300, 300), 300, (4, 12)), ((40, 42, 44), 200, (3, 7))], ids=str)
def test_shared_labels_color_like_separate_ones(shape, count, radius):
    separate = cells(shape, count, radius, 9)
    shared = share_labels(separate, 40)
    colors, n = ncolor.label(shared, return_n=True)
    assert n == ncolor.label(separate, return_n=True)[1]
    # Every cell has one color, and no two that touch share theirs.
    lut = np.zeros(separate.max() + 1, int)
    lut[separate] = colors
    np.testing.assert_array_equal(lut[separate], colors)
    lo, hi = ncolor.connect(separate).T
    assert (lut[lo] != lut[hi]).all()
    # The pieces are the cells, under other numbers.
    pieces, _ = ncolor.split_labels(shared)
    pairs = np.unique(np.stack([separate.ravel(), pieces.ravel()]), axis=1)
    assert pairs.shape[1] == separate.max() + 1 == pieces.max() + 1


def test_thin_diagonal_cells_stay_whole():
    image = np.zeros((40, 60), int)
    r = np.arange(36)
    for i in range(6):
        image[r, r + 3 * i] = i + 1
    colors = ncolor.label(image)
    assert all(n_colors(image, v, colors) == 1 for v in range(1, 7))


def two_pieces():
    image = np.zeros((9, 40), int)
    image[2:7, 1:6] = image[2:7, 20:25] = 1
    image[2:7, 6:10], image[2:7, 16:20] = 2, 3
    return image


def test_calls_by_label_keep_labels_whole():
    image = two_pieces()
    lut = ncolor.label(image, return_lut=True)
    assert lut.shape == (4,)
    whole = ncolor.label(image, split=False)
    np.testing.assert_array_equal(lut[image], whole)
    edges = np.array([[2, 3]])
    colors = ncolor.label(image, extra_edges=edges)
    assert n_colors(image, 1, colors) == 1 and colors[3, 7] != colors[3, 17]
    assert n_colors(image, 1, ncolor.label(image, soft_extra_edges=edges)) == 1


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("options", [{}, {"wrap": True}], ids=str)
def test_split_labels_gives_the_table(engine, options):
    image = share_labels(cells((300, 300), 300, (4, 12), 9), 40).astype(np.int64) * 10**12     # any label values
    pieces, source = engine.split_labels(image, **options)
    np.testing.assert_array_equal(source[pieces], image)
    np.testing.assert_array_equal(np.unique(pieces), np.arange(len(source)))
    labels = np.unique(image)
    assert len(source) > len(labels)
    np.testing.assert_array_equal(source[:len(labels)], labels)
    lut = engine.label(pieces, return_lut=True, **options)
    np.testing.assert_array_equal(lut[pieces], engine.label(image, **options))


def test_huge_labels_come_back():
    image = np.array([[2**63 + 7, 0, 5, 0, 2**63 + 7]], np.uint64)
    pieces, source = ncolor.split_labels(image)
    assert source.dtype == np.uint64
    np.testing.assert_array_equal(source[pieces], image)
    assert ncolor.split_labels(-image.astype(np.int64))[1].dtype == np.int64


def test_a_gap_in_the_numbers_does_not_hide_a_split_label():
    # Label 2 is missing, so there are as many pieces as the largest label.
    image = np.zeros((9, 9), np.int32)
    image[1, 1:3] = image[7, 1:3] = 1
    image[1, 6:8] = 3
    prepared = ncolor.prepare_labels(image, format_input=False, expand=False)
    assert prepared.n_labels == 4


def test_split_labels_of_nothing():
    for shape in ((5, 7), (0, 4)):
        pieces, source = ncolor.split_labels(np.zeros(shape, int))
        assert pieces.shape == shape and not pieces.any() and source.tolist() == [0]


def test_prepared_labels_split_the_same_way():
    image = share_labels(cells((256, 256), 200, (4, 12), 3), 40)
    for split in (True, False):
        prepared = ncolor.prepare_labels(image, split=split)
        np.testing.assert_array_equal(prepared.color(), ncolor.label(image, split=split))
    assert prepared.n_labels == len(np.unique(image)) - 1


@pytest.mark.parametrize("shift", [(0, 0), (3, 0), (0, 3), (3, 3)])
@pytest.mark.parametrize("ndim", [2, 3])
def test_pieces_join_across_seams(shift, ndim):
    image = np.zeros((12,) * ndim, int)
    image[(slice(0, 6),) * ndim] = 1
    image[(slice(6, 12),) * ndim] = 2
    image = np.roll(image, shift, (0, 1))
    prepared = ncolor.prepare_labels(image, wrap=True)
    assert prepared.n_labels == 2
    if any(shift):
        assert ncolor.prepare_labels(image).n_labels > 2


def test_a_mask_is_colored_by_its_components():
    image = np.zeros((20, 20), bool)
    image[1:9, 1:9] = image[1:9, 11:19] = image[11:19, 1:9] = image[11:19, 11:19] = True
    colors, n = ncolor.label(image, return_n=True)
    assert n == 4
    assert ncolor.label(image, split=False).max() == 1


@pytest.mark.parametrize("shape", [(700, 900), (40, 160, 180)])
def test_same_pieces_at_every_thread_count(shape):
    image = share_labels(cells(shape, int(np.prod(shape)) // 400, (4, 9), 5), 40)
    want = ENGINES[0].label(image)
    np.testing.assert_array_equal(ENGINES[1].label(image), want)


def reference(image, wrap):
    """Pieces by their definition: pixels linked by neighbors with one label."""
    flat = image.ravel()
    at = np.arange(image.size)
    around = np.pad(at.reshape(image.shape), 1, **({"mode": "wrap"} if wrap else {"constant_values": -1}))
    links = []
    for step in np.ndindex((3,) * image.ndim):
        there = around[tuple(slice(d, d + n) for d, n in zip(step, image.shape))].ravel()
        links.append(np.where((there >= 0) & (flat[there] == flat), there, at))
    # Every pixel takes the first pixel that any neighbor knows of.
    first, before = at, None
    while not np.array_equal(first, before):
        before = first
        for there in links:
            first = np.minimum(first, first[there])
    out, n = flat.copy(), int(image.max())
    whole = np.unique(flat, return_index=True)[1]
    for piece in np.setdiff1d(np.unique(first[flat > 0]), whole):
        n += 1
        out[first == piece] = n
    return out.reshape(image.shape)


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("shape", [(1, 9), (9, 1), (2, 2), (7, 8), (3, 40), (30, 33), (5, 1, 6), (4, 5, 6), (3, 3, 4, 3), (2, 3, 3, 2, 4)])
def test_pieces_match_the_definition(shape, wrap):
    """On noise, where labels break up in every possible way."""
    rng = np.random.default_rng(1)
    for kinds in (2, 3, 6):
        for _ in range(12):
            image = ncolor.format_labels(rng.integers(0, kinds, shape)).astype(int)
            pieces, _ = ncolor.split_labels(image, wrap=wrap)
            np.testing.assert_array_equal(pieces, reference(image, wrap))


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("shape", [(300, 400), (30, 60, 70), (6, 20, 30, 40)])
def test_threads_find_the_same_pieces(shape, wrap):
    """On noise too: far more pieces to join between threads than cells have."""
    rng = np.random.default_rng(2)
    for kinds in (2, 4, 40):
        image = rng.integers(0, kinds, shape)
        want, sources = ENGINES[0].split_labels(image, wrap=wrap)
        for _ in range(5):
            got, same = ENGINES[1].split_labels(image, wrap=wrap)
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(same, sources)
