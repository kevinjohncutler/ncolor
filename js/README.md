# ncolor for JavaScript

Every ncolor tool in the browser and in Node, without a server. It is the C++
engine the Python package uses, compiled to WebAssembly, so the same call gives
the same bytes. A WebGPU front end colors label images that already live on the
GPU.

```
npm install ncolor-wasm
```

```js
import { createNcolor } from 'ncolor-wasm';

const nc = await createNcolor();
const { colors, n } = nc.label(labels, [height, width]);
```

`labels` is a typed array with the last axis fastest, of any number of
dimensions from two up. Options are the Python keywords in camel case, for
example `softConn` or `expandMode`, with the same defaults.

Separate pieces of a label are separate cells and can get different colors.
`{ split: false }` keeps one color per label, and `splitLabels` returns the
pieces with the label each came from.

For a movie or a stack of widely spaced planes, `label(movie, [frames, height,
width], { expandExcludeAxes: 0 })` grows labels within each frame only, and
`expandAxes: [1, 2]` says the same. `expandLabels` and `expandWithDistance` call
these `excludeAxes` and `axes`.

| tool | result |
|---|---|
| `label`, `prepareLabels`, `colorGraph` | colors for an image, repeated colorings of one image, colors for a graph |
| `connect` | pairs of neighboring labels |
| `splitLabels` | the separate pieces of each label |
| `formatLabels`, `expandLabels`, `connectedComponents`, `regionprops`, `deleteSpurs` | the image tools of the same names in Python |
| `expandWithDistance`, `classDistance`, `labelDistances` | distances between labels |
| `twoHop`, `symmetricGraph`, `anneal` | graph helpers |
| `colorContacts` | the last stages of `label`, for contacts found elsewhere |

`ncolor.d.ts` documents each one. `ncolor.geo` stays in Python, because it finds
neighboring polygons with Shapely. Given the pairs, `colorGraph` colors them.

In a checkout of the repository, import `./ncolor.mjs` and `./gpu.mjs` instead,
after building.

## Building

The npm package comes built. In the repository, `js/build.sh` needs
[Emscripten](https://emscripten.org) and writes to `js/dist`:

| file | use |
|---|---|
| `core.mjs`, `core.wasm` | one thread, works in every page |
| `core-threads.mjs`, `core-threads.wasm` | several threads |
| `ncolor.standalone.mjs` | one thread, WebGPU path included, in a single file to paste into a page; `ncolor-wasm/standalone` on npm |
| `example.html` | a running simulation with that file inside; open it from disk (not on npm) |

`createNcolor()` picks between the first two. Browsers allow threads only on
pages served with these headers, and it falls back to one thread without them:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Calls block until they finish. A page that colors large images should do it in
a Worker.

The first calls are slower than the rest, because a browser starts with a quick
translation of the module and optimizes it while it runs. A 512 x 512 image took
13 ms on the first call, 5 ms on the second, and 3.2 ms after about fifty (one
thread, M5 Max). Create one instance and keep it, and color a small image a few
times at startup if the first frame matters.

## On the GPU

```js
import { createGpuLabeler } from 'ncolor-wasm/gpu';

const gpu = createGpuLabeler(nc, device, [height, width]);
const { colors, colorsByLabel } = await gpu.label(labelBuffer, { n: 6, previous });
```

`labelBuffer` holds one u32 per pixel, with 0 for background. `colors` is a
buffer with one u32 per label, so a shader reads `colors[labels[pixel]]`. The
image never leaves the GPU: only the list of touching pairs does. The result is
the one `nc.label` gives with `{ split: false }`: a label in several pieces keeps
one color. This path covers 2D images, with the other options at their defaults.

## Simulations and time series

Coloring each frame from scratch gives valid colorings that have nothing to do
with each other, so cells flicker. Hand back the last `colorsByLabel` as
`previous` and cells keep their colors where they can. Ask for five or six
colors: with four there is little room to keep anything, and a tissue that
cannot be colored with four costs a long search in every frame.

`nc.label` takes `previous` too. Add `trackLabels: true` on the first frame to
get `colorsByLabel` back.

## Tests

`pytest tests/test_interfaces.py` replays calls recorded from Python through the
C library and through these modules. `js/test/chrome.py` compares the WebGPU
path with the engine in headless Chrome.
