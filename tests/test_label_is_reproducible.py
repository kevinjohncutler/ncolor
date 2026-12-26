"""The same image gets the same coloring, whatever the thread count.

``label`` runs several searches at once and takes the lowest-numbered one that
succeeds. It used to abandon every other search the moment any of them
landed, which let thread scheduling pick the winner: a low-numbered
attempt that would have won got cut off by a high-numbered one that
happened to finish first, so the same image came back with different
(equally valid) colorings from one call to the next, and only above one
thread. A search is now abandoned only once a lower-numbered one has
won, which cannot change the answer.

One thread runs the same searches one after another. It used to run a
different algorithm, which was slower on some images and colored them
differently.

The searches are limited by counted work, never by a clock. A clock runs
out earlier on a busy machine, and hard graphs then came back with another
coloring, or with one color more than asked for.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import ncolor


def _image(seed, n=256, k=140):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n), np.int32)
    for i, (y, x) in enumerate(zip(rng.integers(0, n, k), rng.integers(0, n, k)), 1):
        a[max(0, y - 7):y + 7, max(0, x - 7):x + 7] = i
    return a


def _disks(seed, n=256, k=200):
    """Round, touching cells: the shape that varied most before the fix."""
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n), np.int32)
    yy, xx = np.ogrid[:n, :n]
    for i, (cy, cx, r) in enumerate(zip(rng.integers(0, n, k), rng.integers(0, n, k),
                                        rng.integers(4, 12, k)), 1):
        a[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = i
    return a


IMAGES = [_image(0), _image(1), _disks(2), _disks(3)]


@pytest.mark.parametrize("n_threads", [1, 2, 4])
def test_same_coloring_every_call(n_threads):
    eng = ncolor.Engine(n_threads=n_threads)
    for m in IMAGES:
        first = np.asarray(eng.label(m))
        for _ in range(6):
            assert np.array_equal(np.asarray(eng.label(m)), first)


def test_same_coloring_at_every_thread_count():
    """Engines of different widths agree exactly."""
    engines = [ncolor.Engine(n_threads=t) for t in (1, 2, 4)]
    for m in IMAGES:
        first, *rest = [np.asarray(e.label(m)) for e in engines]
        for other in rest:
            assert np.array_equal(first, other)


def test_same_coloring_while_the_machine_is_busy():
    """Load changes how the searches interleave, not what comes out."""
    eng = ncolor.Engine(n_threads=4)
    refs = [np.asarray(eng.label(m)) for m in IMAGES]
    stop = threading.Event()
    mismatches = []

    def churn():
        other = ncolor.Engine(n_threads=2)
        while not stop.is_set():
            other.label(IMAGES[0])

    busy = [threading.Thread(target=churn, daemon=True) for _ in range(3)]
    for t in busy:
        t.start()
    try:
        for _ in range(4):
            for m, ref in zip(IMAGES, refs):
                if not np.array_equal(np.asarray(eng.label(m)), ref):
                    mismatches.append(int(m.max()))
    finally:
        stop.set()
        for t in busy:
            t.join(timeout=10)
    assert not mismatches


# Graphs that take many restarts of the picker's searches.
HARD_SEEDS = (0, 7, 8, 9, 16, 20, 23)


def _hard_graph(seed, n=300, degree=15):
    """A random graph that greedy passes do not color with 6 colors."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, n, (2, 4 * n * degree))
    pairs = np.unique(np.sort(np.stack([a, b], 1)[a != b], 1), axis=0)
    return rng.permutation(pairs)[:n * degree // 2].astype(np.int32)


@pytest.mark.parametrize("seed", HARD_SEEDS)
def test_same_search_result_at_every_thread_count(seed):
    first, *rest = [np.asarray(ncolor.color_graph(_hard_graph(seed), n_vertices=300, n=6,
                                                  _engine=ncolor.Engine(n_threads=t))) for t in (1, 2, 4)]
    for other in rest:
        assert np.array_equal(first, other)


_COLOR_HARD_GRAPHS = """
import sys
import numpy as np
import ncolor
graphs = [g for g in np.load(sys.argv[1])]
print('ready', flush=True)
for g in graphs:
    print(np.asarray(ncolor.color_graph(g, n_vertices=300, n=6)).tolist(), flush=True)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs a way to pause a process")
def test_same_coloring_when_the_process_barely_runs(tmp_path):
    """Pausing the process makes the clock run without any work being done."""
    graphs = [_hard_graph(seed) for seed in HARD_SEEDS]
    np.save(tmp_path / "graphs.npy", np.stack(graphs))
    want = [np.asarray(ncolor.color_graph(g, n_vertices=300, n=6)).tolist() for g in graphs]
    child = subprocess.Popen([sys.executable, "-c", _COLOR_HARD_GRAPHS, str(tmp_path / "graphs.npy")],
                             stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        give_up = time.monotonic() + 120
        while child.poll() is None and time.monotonic() < give_up:
            os.kill(child.pid, signal.SIGSTOP)
            time.sleep(0.03)
            os.kill(child.pid, signal.SIGCONT)
            time.sleep(0.003)
        got = [json.loads(line) for line in child.stdout]
    finally:
        child.kill()
        child.wait()
    assert got == want


@pytest.mark.parametrize("seed", [0, 8])
def test_earlier_graphs_leave_no_trace(seed):
    """An engine that colored something else gives what a new one gives.

    The exact search used to leave an old coloring in its slot when it
    failed. If that coloring happened to fit the next graph, as it can for
    two nearly equal ones, it was returned.
    """
    def color(engine, graph):
        return np.asarray(ncolor.color_graph(graph, n_vertices=300, n=6, _engine=engine))

    graph = _hard_graph(seed)
    engine = ncolor.Engine(n_threads=2)
    color(engine, graph)
    color(engine, _hard_graph(1))  # the exact search wins here, which swaps the first coloring into its slot
    assert np.array_equal(color(engine, graph[:-3]), color(ncolor.Engine(n_threads=2), graph[:-3]))
