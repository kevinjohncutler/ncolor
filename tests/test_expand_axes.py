"""Expansion along chosen axes only.

The rule is simple to state and so to check: the result equals expanding every
slice along the axes left out by itself, with ordinary lower-dimensional calls,
and stacking the answers.
"""
import itertools

import numpy as np
import pytest

import ncolor
from ncolor._backend import ExpandEngine, Solver
from images import scatter, whole
from interface_cases import cells

SHAPES = [(23, 31), (7, 18, 21), (1, 9, 1, 14), (4, 5, 11, 12), (3, 6, 2, 5, 4)]


def subsets(ndim):
    return [s for k in range(ndim + 1) for s in itertools.combinations(range(ndim), k)]


def seeds(shape, seed=0, density=0.06):
    """Scattered cells of one pixel and small blocks, with some slices left empty."""
    rng = np.random.default_rng(seed)
    image = scatter(shape, density, seed)
    for label in range(int(image.max()) + 1, int(image.max()) + 7):
        image[tuple(slice(i := int(rng.integers(0, n)), i + 3) for n in shape)] = label
    for axis, n in enumerate(shape):
        if n > 2:
            image[(slice(None),) * axis + (int(rng.integers(n)),)] = 0
    return whole(image)


def by_slice(image, excluded, run):
    """``run`` on every slice along ``excluded``; it returns a tuple of arrays."""
    out = None
    for index in np.ndindex(*[image.shape[a] for a in excluded]):
        at = [slice(None)] * image.ndim
        for axis, i in zip(excluded, index):
            at[axis] = i
        found = run(np.ascontiguousarray(image[tuple(at)]))
        if out is None:
            out = tuple(np.empty(image.shape, f.dtype) for f in found)
        for full, part in zip(out, found):
            full[tuple(at)] = part.reshape(full[tuple(at)].shape)   # a pixel comes back as (1,)
    return out


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_equals_expanding_each_slice(shape, p, wrap, threads):
    engine = ExpandEngine(threads)
    image = seeds(shape, len(shape))
    for excluded in subsets(len(shape)):
        kept = [a for a in range(len(shape)) if a not in excluded]
        for mode in ("standard", "clean"):
            options = dict(p=p, wrap=wrap, mode=mode)
            want, = by_slice(image, excluded, lambda s: (engine.expand_labels(s, **options),))
            got = engine.expand_labels(image, exclude_axes=excluded, **options)
            np.testing.assert_array_equal(got, want, err_msg=f"{excluded} {mode}")
            np.testing.assert_array_equal(engine.expand_labels(image, axes=kept, **options), got)
        want = by_slice(image, excluded, lambda s: engine.expand_labels_with_dist(s, p=p, wrap=wrap))
        got = engine.expand_labels_with_dist(image, p=p, wrap=wrap, exclude_axes=excluded)
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g, w, err_msg=f"{excluded} with distance")


@pytest.mark.parametrize("mode", ["standard", "clean"])
@pytest.mark.parametrize("excluded", [(0,), (1,), (2,), (0, 2)])
def test_large_cells(excluded, mode):
    """Big enough to split between threads, with real cells for cleanup to work on."""
    image = whole(cells((40, 52, 60), 90, 1, gap=3))
    engine = ncolor.Engine(n_threads=4)
    want, = by_slice(image, excluded, lambda s: (engine.expand_labels(s, mode=mode),))
    np.testing.assert_array_equal(engine.expand_labels(image, mode=mode, exclude_axes=excluded), want)


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("shape, excluded", [((3, 50000), 0), ((50000, 3), 1), ((50000, 3), 0), ((2, 50000, 2), (0, 2))])
def test_distances_beyond_32_bits(shape, excluded, wrap):
    image = np.zeros(shape, np.int32)
    image.flat[[1, 77, image.size - 2]] = 5, 6, 7
    excluded = np.atleast_1d(excluded)
    engine = ExpandEngine(2)
    want = by_slice(image, excluded, lambda s: engine.expand_labels_with_dist(s, wrap=wrap))
    got = engine.expand_labels_with_dist(image, wrap=wrap, exclude_axes=excluded)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)
    want, = by_slice(image, excluded, lambda s: (engine.expand_labels(s, wrap=wrap, mode="clean"),))
    np.testing.assert_array_equal(engine.expand_labels(image, wrap=wrap, mode="clean", exclude_axes=excluded), want)


def test_choosing_axes():
    image = seeds((4, 1, 9, 10))
    whole = ncolor.expand_labels(image)
    for every in (dict(axes=(0, 1, 2, 3)), dict(axes=[3, -3, 0, -2]), dict(exclude_axes=()), dict(exclude_axes=1)):
        np.testing.assert_array_equal(ncolor.expand_labels(image, **every), whole)
    for none in (dict(axes=()), dict(axes=1), dict(exclude_axes=range(4))):
        np.testing.assert_array_equal(ncolor.expand_labels(image, **none), image)
    frames = ncolor.expand_labels(image, exclude_axes=0)
    assert not np.array_equal(frames, whole)
    for same in (dict(exclude_axes=-4), dict(exclude_axes=np.int64(0)), dict(axes=np.array([2, 3])), dict(axes=(-1, 1, 2))):
        np.testing.assert_array_equal(ncolor.expand_labels(image, **same), frames)
    engine = ncolor.Engine(n_threads=2)
    np.testing.assert_array_equal(engine.expand_labels(image, exclude_axes=0), frames)


@pytest.mark.parametrize("dtype", ["bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int64", "float32", "float64"])
def test_input_types(dtype):
    image = seeds((5, 12, 13)).astype(dtype)
    for p in (1, 2):
        for excluded in (0, 2):
            np.testing.assert_array_equal(ncolor.expand_labels(image, p=p, exclude_axes=excluded),
                                          ncolor.expand_labels(image.astype(np.int32), p=p, exclude_axes=excluded))


@pytest.mark.parametrize("options, error, message", [
    (dict(only=3), ValueError, "axis 3 is out of range"),
    (dict(exclude=-4), ValueError, "axis -4 is out of range"),
    (dict(exclude=2**70), ValueError, "out of range"),
    (dict(only=[1, -2]), ValueError, "axis -2 is repeated"),
    (dict(only=0, exclude=1), ValueError, "not both"),
    (dict(only=[], exclude=[]), ValueError, "not both"),
    (dict(only=1.5), TypeError, "must be an int or a sequence of ints"),
    (dict(exclude="x"), TypeError, "must be an int or a sequence of ints"),
])
def test_bad_axes(options, error, message):
    image = seeds((4, 9, 10))
    names = {"only": "axes", "exclude": "exclude_axes"}
    with pytest.raises(error, match=message):
        ncolor.expand_labels(image, **{names[k]: v for k, v in options.items()})
    names = {"only": "expand_axes", "exclude": "expand_exclude_axes"}
    for call in (ncolor.label, ncolor.prepare_labels):
        with pytest.raises(error, match=message):
            call(image, **{names[k]: v for k, v in options.items()})


def test_empty_images():
    for shape in ((0, 4, 5), (3, 0, 5), (3, 4, 0)):
        for excluded in subsets(3):
            assert ncolor.expand_labels(np.zeros(shape, int), exclude_axes=excluded).shape == shape
            assert ncolor.label(np.zeros(shape, int), expand_exclude_axes=excluded).shape == shape


def movie(frames=9, seed=0):
    """Cells that drift from frame to frame, with room between them.

    The empty frame leaves every cell in two pieces: before it, and after it.
    """
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 48, (30, 2))
    grid = np.stack(np.meshgrid(np.arange(48), np.arange(48), indexing="ij"), -1)[..., None, :]
    out = []
    for _ in range(frames):
        d = np.sqrt(((grid - points) ** 2).sum(-1))
        out.append(np.where(d.min(-1) < 3, d.argmin(-1) + 1, 0))
        points += rng.normal(0, 1.5, points.shape)
    out[4][:] = 0
    return np.stack(out).astype(np.int32)


@pytest.mark.parametrize("mode", ["standard", "clean"])
@pytest.mark.parametrize("options", [{}, {"p": 1}, {"wrap": True}, {"conn": 2}], ids=str)
def test_label_a_movie(mode, options):
    """Growth stays inside each frame; contacts do not."""
    image = movie()
    growth = {k: v for k, v in options.items() if k != "conn"}
    grown = np.stack([ncolor.expand_labels(f, mode=mode, **growth) for f in image])
    assert np.array_equal(np.unique(grown), np.unique(image))
    contact = {k: v for k, v in options.items() if k != "p"}
    want, n = ncolor.label(grown, expand=False, return_lut=True, return_n=True, **contact)
    lut, used = ncolor.label(image, expand_mode=mode, expand_exclude_axes=0, return_lut=True, return_n=True, **options)
    np.testing.assert_array_equal(lut, want)
    assert used == n
    colors, conflicts = ncolor.label(image, expand_mode=mode, expand_axes=(1, 2), split=False,
                                     return_conflicts=True, **options)
    np.testing.assert_array_equal(colors, lut[image])
    assert conflicts == 0
    before, after = grown[:-1], grown[1:]
    meet = (before > 0) & (after > 0) & (before != after)
    assert meet.any() and (lut[before] != lut[after])[meet].all()
    prepared = ncolor.prepare_labels(image, expand_mode=mode, expand_exclude_axes=0, split=False, **options)
    np.testing.assert_array_equal(prepared.color(), colors)
    # With time last the image has to be rearranged on the way in and out.
    np.testing.assert_array_equal(
        ncolor.label(np.moveaxis(image, 0, -1), expand_mode=mode, expand_exclude_axes=-1, split=False, **options),
        np.moveaxis(colors, 0, -1))


@pytest.mark.parametrize("mode", ["standard", "clean"])
def test_weights_use_the_distances_within_a_frame(mode):
    image = movie(seed=3)
    options = dict(weight_objective=1, expand_mode=mode, return_lut=True)
    first = ncolor.label(image, expand_exclude_axes=0, **options)
    last = ncolor.label(np.moveaxis(image, 0, -1), expand_exclude_axes=2, **options)
    middle = ncolor.label(np.moveaxis(image, 0, 1), expand_exclude_axes=1, **options)
    np.testing.assert_array_equal(first, last)
    np.testing.assert_array_equal(first, middle)


@pytest.mark.parametrize("remove_thin", [False, True])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_spur_removal_stays_in_the_frame(axis, remove_thin):
    image = np.moveaxis(movie(seed=5), 0, axis)
    grown, = by_slice(image, [axis], lambda s: (ncolor.expand_labels(s),))
    clean, = by_slice(grown, [axis], lambda s: ncolor.delete_spurs(
        s, kind="labels", threshold=1, max_iters=2, remove_thin=remove_thin)[:1])
    assert (clean != grown).any()
    want, n = Solver(2).label(clean, expand=False, format_input=False, split=False)
    solver = Solver(2)
    _, used = solver.label(image, expand_mode="standard", despur_iters=2, despur_remove_thin=remove_thin,
                           expand_exclude_axes=axis, split=False)
    assert used == n
    np.testing.assert_array_equal(solver.get_last_lut()[clean], want)
