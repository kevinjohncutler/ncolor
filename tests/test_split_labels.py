"""Separate pieces of one label are separate cells."""
import numpy as np
import pytest

import ncolor
from ncolor import connected_components

ENGINES = [ncolor.Engine(t) for t in (1, 4)]


def n_colors(image, label, colors):
    return len(np.unique(colors[image == label]))


def overlapping_disks(size, count, seed):
    """Later disks cover earlier ones, which cuts some labels in pieces."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.int32)
    y, x = np.ogrid[:size, :size]
    for i, (cy, cx, r) in enumerate(zip(rng.integers(0, size, count), rng.integers(0, size, count),
                                        rng.integers(4, 12, count)), 1):
        out[(y - cy) ** 2 + (x - cx) ** 2 <= r * r] = i
    return out


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("seed", range(4))
def test_split_labels_take_four_colors(engine, seed):
    image = overlapping_disks(512, 900, seed)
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


def test_pieces_equal_separate_labels():
    image = overlapping_disks(300, 300, 9)
    pieces = np.zeros_like(image)
    count = 0
    for value in np.unique(image)[1:]:
        found, n = connected_components(image == value)
        pieces[found > 0] = found[found > 0] + count
        count += n
    assert count > len(np.unique(image)) - 1
    a, n_a = ncolor.label(image, return_n=True)
    b, n_b = ncolor.label(pieces, return_n=True)
    assert n_a == n_b
    # Every piece has one color, and no two that touch share theirs.
    assert all(n_colors(pieces, v, a) == 1 for v in range(1, count + 1))
    for lo, hi in ncolor.connect(pieces):
        assert a[pieces == lo][0] != a[pieces == hi][0]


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
    image = overlapping_disks(300, 300, 9).astype(np.int64) * 10**12     # any label values
    pieces, source = engine.split_labels(image, **options)
    np.testing.assert_array_equal(source[pieces], image)
    np.testing.assert_array_equal(np.unique(pieces), np.arange(len(source)))
    labels = np.unique(image)
    assert len(source) > len(labels)
    np.testing.assert_array_equal(source[:len(labels)], labels)
    lut = engine.label(pieces, return_lut=True, **options)
    np.testing.assert_array_equal(lut[pieces], engine.label(image, **options))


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
    image = overlapping_disks(256, 200, 3)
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
    rng = np.random.default_rng(5)
    image = np.repeat(np.repeat(rng.integers(0, 40, [n // 5 for n in shape]), 5, -1), 5, -2)
    want = ENGINES[0].label(image)
    np.testing.assert_array_equal(ENGINES[1].label(image), want)


def reference(image, wrap):
    """Pieces by their definition, one label at a time, joined across the seams."""
    from scipy import ndimage as ndi
    out, n = image.copy(), int(image.max())
    box = np.ones((3,) * image.ndim)
    found = []
    for value in np.unique(image[image > 0]):
        mask = image == value
        pieces, count = ndi.label(mask, box)
        if wrap:
            big, _ = ndi.label(np.pad(mask, 1, mode="wrap"), box)
            tiled = np.pad(pieces, 1, mode="wrap")
            for _ in range(count):
                for group in range(1, big.max() + 1):
                    same = np.unique(tiled[big == group])
                    for other in same[1:]:
                        pieces[pieces == other] = same[0]
                        tiled[tiled == other] = same[0]
        firsts = sorted(np.flatnonzero(pieces == p)[0] for p in np.unique(pieces[pieces > 0]))
        found += [(at, pieces == pieces.flat[at]) for at in firsts[1:]]
    for _, piece in sorted(found, key=lambda f: f[0]):
        n += 1
        out[piece] = n
    return out


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("shape", [(1, 9), (9, 1), (2, 2), (7, 8), (3, 40), (30, 33), (5, 1, 6), (4, 5, 6), (3, 3, 4, 3), (2, 3, 3, 2, 4)])
def test_pieces_match_the_definition(shape, wrap):
    rng = np.random.default_rng(1)
    for kinds in (2, 3, 6):
        for _ in range(12):
            image = ncolor.format_labels(rng.integers(0, kinds, shape)).astype(int)
            pieces, _ = ncolor.split_labels(image, wrap=wrap)
            np.testing.assert_array_equal(pieces, reference(image, wrap))


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("shape", [(300, 400), (30, 60, 70), (6, 20, 30, 40)])
def test_threads_find_the_same_pieces(shape, wrap):
    rng = np.random.default_rng(2)
    for kinds in (2, 4, 40):
        image = rng.integers(0, kinds, shape)
        want, sources = ENGINES[0].split_labels(image, wrap=wrap)
        for _ in range(5):
            got, same = ENGINES[1].split_labels(image, wrap=wrap)
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(same, sources)
