"""The C and WebAssembly interfaces against the Python package.

All three wrap one engine, so the same call must give the same bytes. The
calls and their answers are in ``interface_cases.py``.
"""
import ctypes
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

import ncolor

sys.path.insert(0, str(Path(__file__).parent))
import interface_cases  # noqa: E402
from images import whole  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
I32, U8, F64 = np.int32, np.uint8, np.float64


@pytest.fixture(scope="module")
def cases():
    return interface_cases.cases()


class CLibrary:
    """ncolor_c.h through ctypes, with the call names of the JavaScript wrapper."""

    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        self.lib.ncolor_last_error.restype = ctypes.c_char_p
        self.lib.ncolor_number.restype = ctypes.c_double
        for name in ("engine_new", "options_new", "prepare", "result"):
            getattr(self.lib, f"ncolor_{name}").restype = ctypes.c_void_p
        self.engine = ctypes.c_void_p(self.lib.ncolor_engine_new(3))

    def close(self):
        self.lib.ncolor_engine_free(self.engine)

    def check(self, status):
        if status is None or status < 0:
            raise ValueError(self.lib.ncolor_last_error().decode())
        return status

    @staticmethod
    def pointer(array):
        return array.ctypes.data_as(ctypes.c_void_p)

    @staticmethod
    def dtype(array):
        return 0 if array.dtype == bool else interface_cases.DTYPES.index(array.dtype.name)

    def image(self, array):
        array = np.ascontiguousarray(array)
        shape = np.array(array.shape, np.int64)
        self.held = array, shape
        return self.pointer(array), self.dtype(array), array.ndim, self.pointer(shape)

    def options(self, values):
        o = ctypes.c_void_p(self.lib.ncolor_options_new())
        for name, value in values.items():
            name = name.encode()
            if isinstance(value, str):
                self.check(self.lib.ncolor_set_text(o, name, value.encode()))
            elif isinstance(value, np.ndarray):
                value = np.ascontiguousarray(value)
                self.check(self.lib.ncolor_set_array(
                    o, name, self.pointer(value), self.dtype(value), ctypes.c_int64(value.size)))
            else:
                self.check(self.lib.ncolor_set_number(o, name, ctypes.c_double(value)))
        return o

    def number(self, name):
        return self.lib.ncolor_number(self.engine, name.encode())

    def result(self, name):
        dtype, count = ctypes.c_int(), ctypes.c_int64()
        data = self.lib.ncolor_result(self.engine, name.encode(), ctypes.byref(dtype), ctypes.byref(count))
        if not data:
            raise ValueError(self.lib.ncolor_last_error().decode())
        kind = np.dtype(interface_cases.DTYPES[dtype.value])
        return np.frombuffer(ctypes.string_at(data, count.value * kind.itemsize), kind)

    def run(self, function, *args, options=None):
        """Call ``ncolor_<function>``; arrays and options are converted."""
        o = self.options(options or {})
        converted = [self.pointer(a) if isinstance(a, np.ndarray) else o if a is Ellipsis else a for a in args]
        try:
            return self.check(getattr(self.lib, f"ncolor_{function}")(self.engine, *converted))
        finally:
            self.lib.ncolor_options_free(o)

    def colored(self, n, **found):
        return {"n": n, "nConflicts": self.number("n_conflicts"), "lut": self.result("lut"), **found}

    # One method per tool, taking the recorded arguments.

    def label(self, image, **options):
        colors = np.empty(image.shape, U8)
        return self.colored(self.run("label", *self.image(image), ..., colors, options=options), colors=colors)

    def prepareLabels(self, image, n, **options):
        o, colors = self.options(options), np.empty(image.shape, U8)
        prepared = self.lib.ncolor_prepare(self.engine, *self.image(image), o)
        self.lib.ncolor_options_free(o)
        self.check(prepared)
        prepared = ctypes.c_void_p(prepared)
        used = self.run("color_prepared", prepared, ..., colors, options={"n": n})
        found = self.colored(used, colors=colors, nLabels=self.lib.ncolor_prepared_labels(prepared))
        self.lib.ncolor_prepared_free(prepared)
        return found

    def connect(self, image, **options):
        assert self.run("connect", *self.image(image), ..., options=options) == len(self.result("pairs")) // 2
        return {"value": self.result("pairs")}

    def colorGraph(self, edges, n_vertices, **options):
        colors = np.empty(n_vertices, U8)
        n = self.run("color_graph", edges, len(edges), n_vertices, ..., colors, options=options)
        return self.colored(n, colors=colors)

    def colorContacts(self, labels, hard, soft, **options):
        n = self.run("color_contacts", labels, len(labels), hard, len(hard), soft, len(soft), ..., options=options)
        return self.colored(n, colorsByLabel=self.result("colors_by_label"))

    def formatLabels(self, image, **options):
        out = np.empty(image.shape, I32)
        n = self.run("format_labels", *self.image(image), ..., out, options=options)
        return {"labels": out, "nLabels": n, "nRemoved": self.number("n_removed"),
                "hadDisjoint": self.number("had_disjoint")}

    def expandLabels(self, image, **options):
        out = np.empty(image.shape, I32)
        self.run("expand_labels", *self.image(image), ..., out, options=options)
        return {"value": out}

    def expandWithDistance(self, image, **options):
        out, distance = np.empty(image.shape, I32), np.empty(image.shape, F64)
        self.run("expand_with_distance", *self.image(image), ..., out, distance, options=options)
        return {"labels": out, "distance": distance}

    def connectedComponents(self, image, **options):
        out = np.empty(image.shape, I32)
        n = self.run("connected_components", *self.image(image), ..., out, options=options)
        return {"labels": out, "n": n, **({"sourceLabels": self.result("source_labels")} if options.get("per_label") else {})}

    def splitLabels(self, image, **options):
        out = np.empty(image.shape, I32)
        n = self.run("split_labels", *self.image(image), ..., out, options=options)
        return {"pieces": out, "n": n, "sourceLabels": self.result("source_labels")}

    def regionprops(self, image):
        self.run("regionprops", *self.image(image), ...)
        return {"area": self.result("area"), "bboxMin": self.result("bbox_min"),
                "bboxMax": self.result("bbox_max"), "centroid": self.result("centroid")}

    def deleteSpurs(self, image, **options):
        out = np.empty(image.shape, I32)
        self.run("delete_spurs", *self.image(image), ..., out, options=options)
        return {"image": out, "isMask": self.number("is_mask"), "nRemoved": self.number("n_removed")}

    def classDistance(self, image, class_of, n_classes, **options):
        out = np.empty((n_classes, *image.shape), F64)
        self.run("class_distance", *self.image(image), class_of, len(class_of), n_classes, ..., out, options=options)
        return {"value": out}

    def labelDistances(self, image, n_labels, **options):
        out = np.empty((n_labels, n_labels), F64)
        self.run("label_distances", *self.image(image), n_labels, ..., out, options=options)
        return {"value": out}

    def symmetricGraph(self, u, v, w, n_vertices):
        self.run("symmetric_graph", u, v, w, len(u), n_vertices)
        return {name: self.result(name) for name in ("indptr", "indices", "weights")}

    def twoHop(self, indptr, indices):
        self.run("two_hop", indptr, len(indptr), indices, len(indices))
        return {name: self.result(name) for name in ("indptr", "indices")}

    def anneal(self, colors, indptr, indices, hop_indptr, hop_indices, weights, **options):
        colors = colors.copy()
        self.run("anneal", len(colors), indptr, indices, hop_indptr, hop_indices, indptr, indices, weights, ...,
                 colors, options=options)
        return {"colors": colors, "loss": self.number("loss")}


@pytest.fixture(scope="module")
def c(tmp_path_factory):
    path = os.environ.get("NCOLOR_C_LIBRARY")              # one built beforehand, as with MSVC
    if not path:
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        if os.name == "nt" or not compiler or not shutil.which(compiler[0]):
            pytest.skip("a Unix C++17 compiler driver is needed to build the C library")
        path = tmp_path_factory.mktemp("c") / "libncolor.so"
        build = subprocess.run(
            compiler + ["-std=c++17", "-O1", "-pthread", "-shared", "-fPIC", str(ROOT / "cpp/ncolor_c.cpp"),
                        "-o", str(path)], capture_output=True, text=True, timeout=240)
        assert build.returncode == 0, build.stdout + build.stderr
    library = CLibrary(path)
    yield library
    library.close()


def test_c_library_matches_python(c, cases):
    for case in cases:
        found = getattr(c, case["tool"])(*case["args"], **case["options"])
        for name, want in case["expected"].items():
            message = f"{case['tool']} {case['options']}: {name}"
            if isinstance(want, np.ndarray):
                assert np.asarray(found[name]).tobytes() == np.ascontiguousarray(want).astype(
                    found[name].dtype).tobytes(), message
            else:
                assert found[name] == want, message


def test_c_header_is_plain_c(tmp_path):
    compiler = shutil.which("cc")
    if os.name == "nt" or not compiler:
        pytest.skip("needs a C compiler")
    source = tmp_path / "use.c"
    source.write_text('#include "ncolor_c.h"\nint main(void) { return ncolor_last_error() == 0; }\n')
    done = subprocess.run([compiler, "-std=c99", "-pedantic", "-Wall", "-Werror", "-I", str(ROOT / "cpp"),
                           "-fsyntax-only", str(source)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_c_errors_are_reported(c):
    image = np.array([[1, 1, 0], [0, 2, 2]], I32)
    with pytest.raises(ValueError, match="unknown option 'colour'"):
        c.label(image, colour=3)
    with pytest.raises(ValueError, match="'conn' must be a whole number"):
        c.label(image, conn=1.5)
    with pytest.raises(ValueError, match=r"\(n\+1\) \* \(n\+1\) values"):
        c.label(image, de_table=np.ones(3))
    with pytest.raises(ValueError, match="expand_axes or expand_exclude_axes, not both"):
        c.label(image, expand_axes=0, expand_exclude_axes=1)
    with pytest.raises(ValueError, match="exclude_axes: axis 2 is out of range"):
        c.expandLabels(image, exclude_axes=np.array([0, 2]))
    with pytest.raises(ValueError, match="no result 'pairs'"):
        c.label(image)
        c.result("pairs")
    assert np.isnan(c.number("loss"))


def contacts(expanded):
    """Hard and soft label pairs of a 2D image, read off pixel by pixel."""
    hard, soft = [], []
    padded = np.pad(expanded, 2)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if abs(dy) + abs(dx) == 0:
                continue
            other = np.roll(padded, (-dy, -dx), (0, 1))[2:-2, 2:-2]
            pairs = np.stack([expanded, other], -1)[(expanded > 0) & (other > 0) & (expanded != other)]
            (hard if abs(dy) + abs(dx) == 1 else soft).append(pairs)
    return (np.unique(np.concatenate(hard), axis=0).astype(I32),
            np.unique(np.concatenate(soft), axis=0).astype(I32))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [4, 6])
def test_contacts_found_elsewhere_give_the_same_colors(c, seed, n):
    """A GPU finds contacts in any order, repeats them, and lists both directions."""
    image = interface_cases.cells((90, 110), 90, seed)
    image[image % 7 == 0] = 0                             # gaps in the numbering
    image[image > 0] = image[image > 0] * 3 + 5
    colors, used = ncolor.label(image, n=n, return_n=True)
    hard, soft = contacts(ncolor.expand_labels(image, mode="clean"))
    rng = np.random.default_rng(seed)
    present = np.unique(image[image > 0]).astype(I32)
    for _ in range(3):
        found = c.colorContacts(present, rng.permutation(hard), rng.permutation(np.concatenate([soft, hard, soft])), n=n)
        assert found["n"] == used
        assert np.array_equal(found["colorsByLabel"][image] * (image > 0), colors)


def drift(frames, seed=0):
    """Cells that move a little, with one leaving and one arriving each frame."""
    rng = np.random.default_rng(seed)
    points, ids = rng.uniform(0, 120, (110, 2)), np.arange(1, 111)
    grid = np.stack(np.meshgrid(np.arange(120), np.arange(120), indexing="ij"), -1)[..., None, :]
    for frame in range(frames):
        d = np.sqrt(((grid - points) ** 2).sum(-1))
        near = np.sort(d, -1)
        image = np.where((near[..., 1] - near[..., 0] < 1.2) | (near[..., 0] > 14), 0, d.argmin(-1) + 1)
        present = np.unique(image[image > 0])
        yield np.append(0, ids[present - 1])[whole(image)].astype(I32)
        points = np.clip(points + rng.normal(0, 1.0, points.shape), 0, 119)
        gone = rng.integers(len(ids))
        points[gone], ids[gone] = rng.uniform(0, 120, 2), 111 + frame


def test_previous_colors_are_kept(c):
    frames = list(drift(12))

    def run(keep):
        changed = total = 0
        table = None
        for image in frames:
            found = c.label(image, n=6, **({"previous": table} if keep and table is not None else {"track_labels": True}))
            now, sources = c.result("colors_by_label"), c.result("labels")
            assert np.array_equal(sources[1:], np.unique(image[image > 0]))
            assert np.array_equal(now[image] * (image > 0), found["colors"])
            hard, _ = contacts(ncolor.expand_labels(image, mode="clean"))
            assert found["nConflicts"] == 0 and found["n"] <= 6
            assert (now[hard[:, 0]] != now[hard[:, 1]]).all()
            if table is not None:
                shared = [l for l in sources[1:] if l < len(table) and table[l]]
                total += len(shared)
                changed += sum(now[l] != table[l] for l in shared)
            table = now
        return changed / total

    kept, fresh = run(True), run(False)
    assert kept < 0.1 < 0.4 < fresh


def test_previous_colors_fall_back_when_the_palette_is_too_small(c):
    """Four mutually adjacent cells cannot keep a three-color start."""
    edges = np.array([[a, b] for a in range(4) for b in range(a)], I32)
    found = c.colorGraph(edges, 4, n=3, previous=np.array([1, 1, 2, 3], U8))
    assert found["n"] == 4 and found["nConflicts"] == 0
    assert sorted(found["colors"]) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="colors from 0 to 255"):
        c.colorGraph(edges, 4, previous=np.array([300, 1, 2, 3]))


@pytest.mark.parametrize("module, threads", [("js/ncolor.mjs", 1), ("js/ncolor.mjs", 4),
                                             ("js/dist/ncolor.standalone.mjs", 1)])
def test_webassembly_matches_python(cases, tmp_path, module, threads):
    if not (ROOT / "js/dist/core.wasm").exists() or not shutil.which("node"):
        pytest.skip("needs node and the module that js/build.sh makes")
    interface_cases.write(tmp_path, cases)
    done = subprocess.run(["node", str(ROOT / "js/test/cases.mjs"), str(tmp_path), str(threads), str(ROOT / module)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
