"""Calls that every interface to the engine must answer the same way.

``cases()`` runs the Python package and records each call with its result.
``test_interfaces.py`` replays them through the C library and, when it has
been built, the WebAssembly module. Run as a script with a folder name, it
writes them to disk for the JavaScript test on its own.
"""
import json
import os
import sys

import numpy as np

import ncolor
from ncolor._backend import ExpandEngine, _impl
from images import cut, scatter, share_labels

DTYPES = ["uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float32", "float64"]


def cells(shape, n, seed, gap=1.6, wrap=False):
    """Cells grown from random points, with background where two come close."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, shape, (n, len(shape)))
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)[..., None, :]
    delta = np.abs(grid - points)
    if wrap:
        delta = np.minimum(delta, np.array(shape) - delta)
    d = np.sqrt((delta ** 2).sum(-1))
    near = np.sort(d, -1)
    out = d.argmin(-1) + 1
    out[(near[..., 1] - near[..., 0] < gap) | (near[..., 0] > 2.5 * (np.prod(shape) / n) ** (1 / len(shape)))] = 0
    return out.astype(np.int32)


def cases():
    out = []
    engine = ExpandEngine(2)

    def add(tool, *args, options=None, **expected):
        out.append({"tool": tool, "args": list(args), "options": options or {}, "expected": expected})

    def label(image, **options):
        colors, n = ncolor.label(image, return_n=True, **options)
        solver = ncolor.Engine(1)
        _, conflicts = solver.label(image, return_conflicts=True, **options)
        lut = solver._solver.get_last_lut()      # of the same call: separate pieces count as cells
        add("label", image, options=options, colors=colors, n=n, lut=lut, nConflicts=conflicts)

    flat, small, volume = cells((96, 130), 70, 1), cells((40, 50), 18, 2), cells((18, 22, 26), 40, 3)
    torus = cells((64, 80), 40, 4, wrap=True)
    line = np.repeat([0, 3, 3, 9, 0, 0, 5, 5, 2], 3).astype(np.int32)

    for dtype in DTYPES:
        label(small.astype(dtype))
    label(small > 0)
    for image in (share_labels(flat, 12), cut(flat, 10), share_labels(volume, 12), cut(volume, 8)):
        label(image)                                     # labels in several pieces
        label(image, split=False)
    label(small.astype(np.int64) * 10**12)               # beyond int32
    label(small.astype(np.uint64) * np.uint64(10**17))
    for image in (flat, volume, np.zeros((5, 7), np.int32), np.zeros((0, 4), np.int32), np.ones((3, 3), np.int32)):
        label(image)
    for options in ({"n": 5}, {"n": 6, "conn": 2}, {"expand": False}, {"expand_mode": "standard"}, {"p": 1},
                    {"p": 1, "expand_mode": "standard"}, {"first_seen": True}, {"clean_mask": True},
                    {"soft_conn": 0}, {"soft_radius": 3}, {"connect_radius": 2, "min_contact": 4},
                    {"weight_objective": "max", "weight_mode": "harmonic"}, {"weight_objective": -1, "weight_mode": "mean"},
                    {"weight_objective": 1, "n": 4, "de_table": 1 - np.eye(5)},
                    {"extra_edges": np.array([[1, 9], [2, 30], [4, 55]])},
                    {"soft_extra_edges": np.array([[1, 9], [2, 30]])},
                    {"max_depth": 1, "n": 2}, {"format_input": False}):
        label(flat, **options)
        if "extra_edges" not in options and "soft_extra_edges" not in options:
            label(volume, **options)
    for options in ({"expand_exclude_axes": 0}, {"expand_axes": np.array([0, -1])},
                    {"expand_exclude_axes": np.array([2]), "expand_mode": "standard", "p": 1, "wrap": True}):
        label(volume, **options)
    label(torus, wrap=True)
    label(torus, wrap=True, expand_mode="standard")
    label(scatter((680, 680), 0.15))                     # 69,000 cells, colored in blocks

    prepared = ncolor.prepare_labels(flat, conn=2)
    for n in (4, 6):
        colors, used = prepared.color(n=n, return_n=True)
        add("prepareLabels", flat, n, options={"conn": 2}, nLabels=prepared.n_labels, n=used, colors=colors)

    for image, options in ((flat, {}), (volume, {"conn": 3}), (torus, {"wrap": True})):
        add("connect", image, options=options, value=_impl.Solver(2).connect(image, **options))

    rng = np.random.default_rng(5)
    for vertices, count in ((1, 0), (30, 60), (400, 1100), (60, 900)):
        edges = rng.integers(0, vertices, (count, 2), dtype=np.int32)
        soft = rng.integers(0, vertices, (count, 2), dtype=np.int32)
        for options in ({}, {"n": 6}, {"soft_edges": soft}):
            colors, n, conflicts = ncolor.color_graph(edges, vertices, return_n=True, return_conflicts=True, **options)
            add("colorGraph", edges, vertices, options=options, colors=colors, n=n, nConflicts=conflicts)

    messy = flat.copy()                                  # with labels in several pieces
    messy[::7] = 0
    messy[messy == 3] = 5
    for options in ({}, {"clean": True}, {"clean": True, "min_area": 30}, {"despur": True}, {"first_seen": True},
                    {"background": 5}, {"ignore": True, "clean": True}):
        image = messy.astype(np.int16)
        labels, n, removed, disjoint = engine.format_labels(image, **{"min_area": 9, **options}, report=True)
        add("formatLabels", image, options=options, labels=labels, nLabels=n, nRemoved=removed, hadDisjoint=disjoint)

    for image in (flat, volume, line):
        for options in ({}, {"p": 1}, {"mode": "clean"}, {"wrap": True}, {"wrap": True, "mode": "clean", "p": 1}):
            add("expandLabels", image, options=options, value=ncolor.expand_labels(image, **options))
    for options in ({"exclude_axes": 0}, {"axes": np.array([0, -1]), "mode": "clean"}, {"axes": 1, "p": 1},
                    {"axes": np.array([], np.int32)}):
        add("expandLabels", volume, options=options, value=ncolor.expand_labels(volume, **options))
    for options in ({}, {"p": 1}, {"wrap": True}, {"exclude_axes": -1}):
        labels, distance = engine.expand_labels_with_dist(torus, **options)
        add("expandWithDistance", torus, options=options, labels=labels, distance=distance)

    for image, conn in ((flat > 0, 1), (volume > 0, 3), (messy > 0, None), (line, None)):
        labels, n = ncolor.connected_components(image, conn)
        add("connectedComponents", image, options={} if conn is None else {"conn": conn}, labels=labels, n=n)
    labels, n, sources = engine.components_per_label(messy)
    add("connectedComponents", messy, options={"per_label": True}, labels=labels, n=n, sourceLabels=sources)

    for image, options in ((messy, {}), (torus, {"wrap": True}), (torus, {})):
        pieces, source = ncolor.split_labels(image, **options)
        add("splitLabels", image, options=options, pieces=pieces, n=len(source) - 1, sourceLabels=source)

    for image in (flat, volume):
        props = ncolor.regionprops(image)
        add("regionprops", image, area=props["area"], bboxMin=props["bbox_min"], bboxMax=props["bbox_max"],
            centroid=props["centroid"])

    spiky = messy > 0
    spiky[20:60, 40] = True
    for options in ({}, {"mode": "total"}, {"hole_threshold": 0, "threshold": 3}, {"max_iter": 2}):
        add("deleteSpurs", spiky, options=options, image=ncolor.delete_spurs(spiky, **options), isMask=True)
    for options in ({}, {"remove_thin": True}, {"max_iters": -1, "threshold": 2}):
        image, removed = ncolor.delete_spurs(messy, **options)
        add("deleteSpurs", messy, options=options, image=image, nRemoved=removed, isMask=False)

    n = int(small.max())
    class_of = np.arange(n + 1, dtype=np.int32) % 4
    for options in ({}, {"p": 1, "wrap": True}):
        add("classDistance", small, class_of, 3, options=options,
            value=engine.per_class_min_edt(small, class_of, 3, **options))
        add("labelDistances", small, n, options=options, value=engine.pairwise_nearest_distance(small, n, **options))

    pairs = ncolor.connect(ncolor.expand_labels(flat)) - 1
    vertices = int(flat.max())
    weight = rng.random(len(pairs))
    indptr, indices, weights = _impl.symmetric_pair_csr(pairs[:, 0], pairs[:, 1], weight, vertices)
    add("symmetricGraph", pairs[:, 0].copy(), pairs[:, 1].copy(), weight, vertices,
        indptr=indptr, indices=indices, weights=weights)
    hop_indptr, hop_indices = _impl.two_hop_csr(indptr, indices)
    add("twoHop", indptr, indices, indptr=hop_indptr, indices=hop_indices)
    start = ncolor.color_graph(pairs, vertices, n=6)
    better, loss = _impl.kempe_sa(start, indptr, indices, hop_indptr, hop_indices, indptr, indices, weights,
                                  n_colors=6, n_iters=3000)
    add("anneal", start, indptr, indices, hop_indptr, hop_indices, weights,
        options={"n_colors": 6, "n_iters": 3000}, colors=better, loss=loss)
    return out


def write(folder, found):
    """Arrays go into one binary file, everything else into a JSON file."""
    blob = bytearray()

    def encode(value):
        if isinstance(value, np.ndarray):
            value = np.ascontiguousarray(value)
            if value.dtype == bool:
                value = value.astype(np.uint8)
            blob.extend(b"\0" * (-len(blob) % 8))
            entry = {"dtype": value.dtype.name, "shape": list(value.shape), "at": len(blob)}
            blob.extend(value.tobytes())
            return entry
        return value.item() if isinstance(value, np.generic) else value

    index = [{"tool": c["tool"], "args": [encode(a) for a in c["args"]],
              "options": {k: encode(v) for k, v in c["options"].items()},
              "expected": {k: encode(v) for k, v in c["expected"].items()}} for c in found]
    with open(os.path.join(folder, "cases.json"), "w") as f:
        json.dump(index, f)
    with open(os.path.join(folder, "cases.bin"), "wb") as f:
        f.write(blob)


if __name__ == "__main__":
    write(sys.argv[1], cases())
