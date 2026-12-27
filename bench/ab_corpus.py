"""Build the benchmark corpus once and save it, so both builds under
comparison see byte-identical inputs.

Generating the arrays inside each build would let a change to the
generators masquerade as a performance difference, and would put the
random draws in a different order for each. One .npz, loaded by both.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
from images import cells  # noqa: E402


def voronoi(H, n, seed):
    """Every region touches its neighbors: the densest adjacency graph a
    real image produces, and no background at all."""
    rng = np.random.default_rng(seed)
    pts = rng.integers(0, H, size=(n, 2))
    yy, xx = np.mgrid[:H, :H]
    d = ((yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2)
    return (np.argmin(d, axis=-1) + 1).astype(np.int32)


def voronoi3d(H, n, seed):
    """Densely packed 3D cells, as in tissue: about 14 neighbors per
    cell, so the adjacency tables hold far more pairs per label than in
    2D. The cell counts used below put 6 slots per cell just under a
    power of two, where the fused scan's tables used to overflow."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    seeds = np.zeros((H,) * 3, np.int32)
    seeds[tuple(rng.integers(0, H, (3, n)))] = np.arange(1, n + 1)
    _, ind = ndi.distance_transform_edt(seeds == 0, return_indices=True)
    m = seeds[tuple(ind)]
    return np.searchsorted(np.unique(m), m).astype(np.int32) + 1


def filaments(H, n, seed):
    """Long thin objects, as bacteria or neurites: high perimeter per
    area, so many adjacencies per cell. One ends where it meets another."""
    rng = np.random.default_rng(seed)
    m = np.zeros((H, H), np.int32)
    for i in range(1, n + 1):
        y, x = rng.integers(0, H, 2)
        L, w = rng.integers(H // 10, H // 4), rng.integers(1, 4)
        turned = m if rng.random() < 0.5 else m.T
        path = turned[y:y + w, x:x + L]
        met = path.any(axis=0)
        path[:, :np.argmax(met) if met.any() else None] = i
    return np.searchsorted(np.unique(m), m).astype(np.int32)


def tiles(H, block):
    """As many cells per pixel as the scan will ever see, but a graph
    ncolor can actually color.

    A random label per pixel is the obvious stress case and the wrong
    one: 65536 mutually adjacent cells need thousands of colors, the
    uint8 output saturates at 255, and the cells that lose out come back
    as background. A grid
    of small blocks keeps the punishing cell count and the huge adjacency
    graph while staying 4-colorable and deterministic.
    """
    n = H // block
    ids = np.arange(n * n, dtype=np.int32).reshape(n, n) + 1
    return np.kron(ids, np.ones((block, block), np.int32))


def sparse(H, n, seed, frac=0.02):
    r = max(2, int(np.sqrt(frac * H * H / max(1, n) / np.pi)))
    return cells((H, H), n, (r, r), seed)


def wide_ids(H, n, seed):
    """Labels that are not 1..N: format_labels has to compact them."""
    rng = np.random.default_rng(seed)
    base = cells((H, H), n, (4, max(6, H // 40)), seed)
    ids = rng.choice(np.arange(1, 2 ** 20), size=int(base.max()) + 1, replace=False)
    ids[0] = 0
    return ids[base].astype(np.int32)


def build():
    c = {}
    for s in (0, 1, 2):                       # several draws of the same kind
        c[f"cells2d_1024_s{s}"] = cells((1024, 1024), 130, (8, 34), s)
    c["cells2d_512"] = cells((512, 512), 40, (6, 20), 0)
    c["cells2d_2048"] = cells((2048, 2048), 520, (12, 68), 0)
    c["cells2d_4096"] = cells((4096, 4096), 2100, (16, 136), 0)
    c["aniso_512x4096"] = cells((512, 4096), 260, (8, 34), 0)
    c["mixed_1024"] = cells((1024, 1024), 600, (8, 25), 0)
    c["mixed_2048"] = cells((2048, 2048), 2400, (17, 51), 1)
    c["voronoi_512"] = voronoi(512, 400, 0)
    c["voronoi_1024"] = voronoi(1024, 1200, 1)
    c["filaments_1024"] = filaments(1024, 700, 0)
    c["tiles_1024_b4"] = tiles(1024, 4)          # 65536 cells, 4-colorable
    c["sparse_2048"] = sparse(2048, 900, 0)
    c["many_labels_1024"] = cells((1024, 1024), 9000, (8, 25), 2)
    c["wide_ids_1024"] = wide_ids(1024, 500, 0)
    c["cells3d_64"] = cells((64,) * 3, 120, (3, 8), 0)
    c["cells3d_128"] = cells((128,) * 3, 700, (3, 10), 0)
    c["cells3d_192"] = cells((192,) * 3, 1800, (3, 12), 1)
    c["voronoi3d_128"] = voronoi3d(128, 2700, 0)
    c["voronoi3d_192"] = voronoi3d(192, 10900, 1)
    fx = REPO / "test_files" / "synthetic_800.npz"
    if fx.exists():
        c["fixture_800"] = np.load(fx)["labels"].astype(np.int32)
    return c


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else REPO / "bench_outputs" / "corpus.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    cases = build()
    np.savez_compressed(out, **cases)
    total = sum(a.nbytes for a in cases.values())
    print(f"wrote {out}  {len(cases)} cases, {total / 1e6:.0f} MB in memory")
    for k, v in cases.items():
        print(f"  {k:22s} {str(v.shape):18s} labels={int(v.max()):7d} "
              f"fill={float((v > 0).mean()):.2f}")
