/*
 * ncolor for JavaScript: every tool in the package, in browsers and in Node.
 *
 *     import { createNcolor } from './ncolor.mjs';
 *     const nc = await createNcolor();
 *     const { colors, n } = nc.label(labels, [height, width]);
 *
 * The work happens in the C++ engine, compiled to WebAssembly from the source
 * the Python package uses. This file only moves arguments and results across,
 * so defaults and rules live in the engine and the two give the same output.
 *
 * Images are typed arrays with the last axis fastest, plus their shape. Nested
 * plain arrays work too and need no shape. Options have the Python names in
 * camel case, for example ``softExtraEdges``.
 */

import { loadCore } from './load.mjs';

// In the order of ncolor_dtype in ncolor_c.h.
const TYPES = [Uint8Array, Uint16Array, Uint32Array, BigUint64Array,
               Int8Array, Int16Array, Int32Array, BigInt64Array,
               Float32Array, Float64Array];

const typeCode = (data) => {
  const code = TYPES.findIndex((T) => data instanceof T);
  if (code >= 0) return code;
  if (data instanceof Uint8ClampedArray) return 0;
  throw new TypeError(`ncolor: unsupported array type ${data?.constructor?.name}`);
};

// Typed arrays pass through. Plain arrays, nested or not, become int32 when
// every value fits, and float64 otherwise.
const toTyped = (data) => {
  if (ArrayBuffer.isView(data)) return data;
  if (!Array.isArray(data)) throw new TypeError('ncolor: expected an array');
  const flat = data.flat(Infinity).map(Number);
  return flat.every((v) => (v | 0) === v) ? Int32Array.from(flat) : Float64Array.from(flat);
};
const toInt32 = (data) => (data instanceof Int32Array ? data : Int32Array.from(toTyped(data), Number));

const nestedShape = (data) => {
  const shape = [];
  for (let level = data; Array.isArray(level); level = level[0]) shape.push(level.length);
  return shape;
};

const camelToSnake = (name) =>
  /^[A-Z]|_/.test(name) ? name : name.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`);

/** Colors a snapshot from ``prepareLabels`` as often as needed. */
class PreparedLabels {
  #color; #free;
  constructor(shape, nLabels, color, free) {
    this.shape = shape;
    this.nLabels = nLabels;
    this.#color = color;
    this.#free = free;
  }
  color(options) {
    if (!this.#free) throw new Error('ncolor: this snapshot was freed');
    return this.#color(options);
  }
  free() {
    this.#free?.();
    this.#free = null;
  }
}

class Ncolor {
  #core; #engine;

  constructor(core, threads) {
    this.#core = core;
    this.#engine = core._ncolor_engine_new(threads);
    if (!this.#engine) throw this.#error();
  }

  /** Threads this engine runs on. */
  get threads() { return this.#core._ncolor_engine_threads(this.#engine); }

  /** Hand the engine's buffers back; the next call allocates them again. */
  releaseBuffers() { this.#check(this.#core._ncolor_engine_release(this.#engine)); }

  /** Stop the threads. The object cannot be used afterwards. */
  free() {
    if (!this.#engine) return;
    this.#core._ncolor_engine_free(this.#engine);
    this.#engine = 0;
    this.#core.PThread?.terminateAllThreads();
  }

  // ---- Coloring ----

  /**
   * Color a label image. Returns ``colors`` (one byte per pixel), ``n``,
   * ``nConflicts``, ``nSoftViolations``, and ``lut`` (color by compact cell
   * number). Separate pieces of a label are cells of their own, numbered after
   * the labels, unless ``split`` is false or the call goes by label
   * (``trackLabels``, ``previous``, explicit edges, or no image).
   * Pass ``image: false`` to skip ``colors``, or ``out`` to reuse an
   * array. With ``trackLabels`` or ``previous`` it adds ``labels`` and
   * ``colorsByLabel``; hand the latter back as ``previous`` to keep colors
   * from one frame to the next.
   */
  label(labels, shape, options = {}) {
    const { image = true, out, ...rest } = options;
    return this.#withImage(labels, shape, rest, (at, set, scope) => {
      const pixels = image ? scope.output(Uint8Array, at.size, out) : null;
      const n = this.#check(this.#core._ncolor_label(this.#engine, ...at.args, set, pixels?.ptr ?? 0));
      return this.#colored(n, pixels, rest.trackLabels || rest.previous);
    });
  }

  /** Do the image work once, then call ``color`` on the result repeatedly. */
  prepareLabels(labels, shape, options = {}) {
    const core = this.#core;
    return this.#withImage(labels, shape, options, (at, set) => {
      const p = core._ncolor_prepare(this.#engine, ...at.args, set);
      if (!p) throw this.#error();
      return new PreparedLabels(at.shape, core._ncolor_prepared_labels(p), ({ image = true, out, ...rest } = {}) =>
        this.#scoped((scope) => {
          const pixels = image ? scope.output(Uint8Array, at.size, out) : null;
          return this.#colored(this.#check(core._ncolor_color_prepared(
            this.#engine, p, scope.options(rest), pixels?.ptr ?? 0)), pixels);
        }), () => core._ncolor_prepared_free(p));
    });
  }

  /** Color a graph given 0-indexed vertex pairs, flat or nested. */
  colorGraph(edges, options = {}) {
    const { nVertices, out, ...rest } = options;
    return this.#scoped((scope) => {
      const [ptr, count] = scope.edges(edges);
      const vertices = nVertices ?? this.#check(this.#core._ncolor_vertex_count(ptr, count));
      const colors = scope.output(Uint8Array, Math.max(vertices, 0), out);
      return this.#colored(this.#check(this.#core._ncolor_color_graph(
        this.#engine, ptr, count, vertices, scope.options(rest), colors.ptr)), colors);
    });
  }

  /**
   * The last stages of ``label``, for contacts found elsewhere, such as on a
   * GPU. ``labels`` holds every label present in ascending order; ``hard`` and
   * ``soft`` hold pairs of them.
   */
  colorContacts(labels, hard, soft = [], options = {}) {
    return this.#scoped((scope) => {
      const present = toInt32(labels);
      return this.#colored(this.#check(this.#core._ncolor_color_contacts(
        this.#engine, scope.put(present), present.length, ...scope.edges(hard), ...scope.edges(soft),
        scope.options(options))), null, true);
    });
  }

  // ---- Label images ----

  /** Pairs of neighboring labels, flat: [a0, b0, a1, b1, ...]. */
  connect(labels, shape, options = {}) {
    return this.#withImage(labels, shape, options, (at, set) => {
      this.#check(this.#core._ncolor_connect(this.#engine, ...at.args, set));
      return this.#result('pairs');
    });
  }

  /** Renumber labels to 1..N with background 0. */
  formatLabels(labels, shape, options = {}) {
    const { out, ...rest } = options;
    return this.#withImage(labels, shape, rest, (at, set, scope) => {
      const image = scope.output(Int32Array, at.size, out);
      const nLabels = this.#check(this.#core._ncolor_format_labels(this.#engine, ...at.args, set, image.ptr));
      return { labels: image.read(), nLabels, nRemoved: this.#number('n_removed'),
               hadDisjoint: !!this.#number('had_disjoint') };
    });
  }

  /**
   * Grow labels over the background. ``axes`` or ``excludeAxes`` limits growth
   * to some axes, for example ``excludeAxes: 0`` to keep the frames of a movie
   * apart.
   */
  expandLabels(labels, shape, options = {}) {
    const { out, ...rest } = options;
    return this.#withImage(labels, shape, rest, (at, set, scope) => {
      const image = scope.output(Int32Array, at.size, out);
      this.#check(this.#core._ncolor_expand_labels(this.#engine, ...at.args, set, image.ptr));
      return image.read();
    });
  }

  /** The same, with each pixel's distance to its label. */
  expandWithDistance(labels, shape, options = {}) {
    return this.#withImage(labels, shape, options, (at, set, scope) => {
      const image = scope.output(Int32Array, at.size), distance = scope.output(Float64Array, at.size);
      this.#check(this.#core._ncolor_expand_with_distance(this.#engine, ...at.args, set, image.ptr, distance.ptr));
      return { labels: image.read(), distance: distance.read() };
    });
  }

  /** Number connected regions. ``perLabel`` joins only equal values. */
  connectedComponents(image, shape, options = {}) {
    const { out, ...rest } = options;
    return this.#withImage(image, shape, rest, (at, set, scope) => {
      const labels = scope.output(Int32Array, at.size, out);
      const n = this.#check(this.#core._ncolor_connected_components(this.#engine, ...at.args, set, labels.ptr));
      const found = { labels: labels.read(), n };
      if (rest.perLabel) found.sourceLabels = this.#result('source_labels');
      return found;
    });
  }

  /**
   * Give each separate piece of a label a number, as ``label`` does before it
   * colors. ``sourceLabels[piece]`` is the label the piece came from.
   */
  splitLabels(labels, shape, options = {}) {
    const { out, ...rest } = options;
    return this.#withImage(labels, shape, rest, (at, set, scope) => {
      const pieces = scope.output(Int32Array, at.size, out);
      const n = this.#check(this.#core._ncolor_split_labels(this.#engine, ...at.args, set, pieces.ptr));
      return { pieces: pieces.read(), n, sourceLabels: this.#result('source_labels') };
    });
  }

  /**
   * Area, bounding box (the upper end is exclusive), and centroid of labels
   * 1..N. All but ``area`` hold one value per axis for each label.
   */
  regionprops(labels, shape, options = {}) {
    return this.#withImage(labels, shape, options, (at, set) => ({
      nLabels: this.#check(this.#core._ncolor_regionprops(this.#engine, ...at.args, set)),
      area: this.#result('area'),
      bboxMin: this.#result('bbox_min'),
      bboxMax: this.#result('bbox_max'),
      centroid: this.#result('centroid'),
    }));
  }

  /** Remove spurs from a mask or a label image. */
  deleteSpurs(image, shape, options = {}) {
    const { out, ...rest } = options;
    return this.#withImage(image, shape, rest, (at, set, scope) => {
      const cleaned = scope.output(Int32Array, at.size, out);
      this.#check(this.#core._ncolor_delete_spurs(this.#engine, ...at.args, set, cleaned.ptr));
      const isMask = !!this.#number('is_mask');
      return isMask ? { image: cleaned.read(), isMask }
        : { image: cleaned.read(), isMask, nRemoved: this.#number('n_removed') };
    });
  }

  // ---- Distances between labels ----

  /** One distance image per class; ``classOf[u]`` is the class of label u. */
  classDistance(labels, shape, classOf, nClasses, options = {}) {
    return this.#withImage(labels, shape, options, (at, set, scope) => {
      const classes = toInt32(classOf), distance = scope.output(Float64Array, at.size * nClasses);
      this.#check(this.#core._ncolor_class_distance(
        this.#engine, ...at.args, scope.put(classes), classes.length, nClasses, set, distance.ptr));
      return distance.read();
    });
  }

  /** An nLabels by nLabels table of nearest distances. */
  labelDistances(labels, shape, nLabels, options = {}) {
    return this.#withImage(labels, shape, options, (at, set, scope) => {
      const table = scope.output(Float64Array, nLabels * nLabels);
      this.#check(this.#core._ncolor_label_distances(this.#engine, ...at.args, nLabels, set, table.ptr));
      return table.read();
    });
  }

  // ---- Graphs as compressed sparse rows ----

  /** Pairs of vertices exactly two steps apart. */
  twoHop(indptr, indices) {
    return this.#scoped((scope) => {
      const rows = toInt32(indptr), columns = toInt32(indices);
      this.#check(this.#core._ncolor_two_hop(
        this.#engine, scope.put(rows), rows.length, scope.put(columns), columns.length));
      return { indptr: this.#result('indptr'), indices: this.#result('indices') };
    });
  }

  /** Both directions of weighted pairs (u[i], v[i], w[i]). */
  symmetricGraph(u, v, w, nVertices) {
    return this.#scoped((scope) => {
      const from = toInt32(u), to = toInt32(v), weights = Float64Array.from(w);
      if (from.length !== to.length || from.length !== weights.length)
        throw new RangeError('ncolor: u, v, and w must have the same length');
      this.#check(this.#core._ncolor_symmetric_graph(
        this.#engine, scope.put(from), scope.put(to), scope.put(weights), from.length, nVertices));
      return { indptr: this.#result('indptr'), indices: this.#result('indices'), weights: this.#result('weights') };
    });
  }

  /**
   * Improve a coloring against same-colored two-hop neighbors and a weighted
   * penalty graph. Graphs are ``{ indptr, indices }``; ``penalty`` also has
   * ``weights``.
   */
  anneal(colors, graph, twoHop, penalty, options = {}) {
    return this.#scoped((scope) => {
      const initial = Uint8Array.from(colors), improved = scope.output(Uint8Array, initial.length);
      improved.write(initial);
      const csr = [graph, twoHop, penalty].flatMap(({ indptr, indices }) => {
        const rows = toInt32(indptr), columns = toInt32(indices);
        if (rows.length !== initial.length + 1 || rows[rows.length - 1] !== columns.length)
          throw new RangeError('ncolor: graph arrays do not match the number of colors');
        return [scope.put(rows), scope.put(columns)];
      });
      const weights = Float64Array.from(penalty.weights);
      if (weights.length !== penalty.indices.length) throw new RangeError('ncolor: one weight per index is needed');
      this.#check(this.#core._ncolor_anneal(this.#engine, initial.length, ...csr, scope.put(weights),
        scope.options(options), improved.ptr));
      return { colors: improved.read(), loss: this.#number('loss') };
    });
  }

  // ---- Moving data in and out of WebAssembly memory ----

  // Memory can grow during any call, so views are made fresh each time.
  #view(Type, ptr, length) { return new Type(this.#core.wasmMemory.buffer, ptr >>> 0, length); }

  #text(ptr) {
    const bytes = this.#view(Uint8Array, ptr);
    return new TextDecoder().decode(bytes.slice(0, bytes.indexOf(0)));
  }

  #error() { return new Error(`ncolor: ${this.#text(this.#core._ncolor_last_error())}`); }

  #check(status) {
    if (status < 0) throw this.#error();
    return status;
  }

  // Run ``body`` with helpers whose allocations are freed afterwards.
  #scoped(body) {
    const core = this.#core, owned = [];
    if (!this.#engine) throw new Error('ncolor: this engine was freed');
    const alloc = (bytes) => {
      const ptr = core._malloc(Math.max(bytes, 1));
      if (!ptr) throw new RangeError('ncolor: out of memory');
      owned.push(ptr);
      return ptr;
    };
    const put = (data) => {
      const ptr = alloc(data.byteLength);
      this.#view(Uint8Array, ptr, data.byteLength).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      return ptr;
    };
    let set = 0;
    const scope = {
      put,
      text: (value) => put(new TextEncoder().encode(`${value}\0`)),
      edges: (pairs) => {
        const flat = toInt32(pairs);
        if (flat.length % 2) throw new RangeError('ncolor: edges must be pairs');
        return [put(flat), flat.length / 2];
      },
      output: (Type, length, target) => {
        if (target && (!(target instanceof Type) || target.length !== length))
          throw new RangeError(`ncolor: out must be a ${Type.name} of length ${length}`);
        const ptr = alloc(length * Type.BYTES_PER_ELEMENT), view = () => this.#view(Type, ptr, length);
        return { ptr, write: (data) => view().set(data),
                 read: () => (target ? (target.set(view()), target) : view().slice()) };
      },
      options: (values) => {
        const given = Object.entries(values).filter(([, value]) => value !== undefined && value !== null);
        if (!given.length) return 0;
        set = core._ncolor_options_new();
        for (const [name, value] of given) {
          const key = scope.text(camelToSnake(name));
          if (typeof value === 'string') this.#check(core._ncolor_set_text(set, key, scope.text(value)));
          else if (typeof value === 'object') {
            const data = toTyped(value);
            this.#check(core._ncolor_set_array(set, key, put(data), typeCode(data), BigInt(data.length)));
          } else this.#check(core._ncolor_set_number(set, key, Number(value)));
        }
        return set;
      },
    };
    try {
      return body(scope);
    } finally {
      if (set) core._ncolor_options_free(set);
      for (const ptr of owned) core._free(ptr);
    }
  }

  // The same for functions that take an image and options.
  #withImage(image, shape, options, body) {
    const data = toTyped(image);
    const extents = Array.from(shape ?? (Array.isArray(image) ? nestedShape(image) : [data.length]), Number);
    if (extents.reduce((a, b) => a * b, 1) !== data.length)
      throw new RangeError(`ncolor: shape [${extents}] does not match ${data.length} values`);
    return this.#scoped((scope) => body({
      args: [scope.put(data), typeCode(data), extents.length, scope.put(BigInt64Array.from(extents, BigInt))],
      shape: extents, size: data.length,
    }, scope.options(options), scope));
  }

  #number(name) {
    return this.#scoped((scope) => this.#core._ncolor_number(this.#engine, scope.text(name)));
  }

  // A named array from the latest call. 64-bit integers become plain numbers.
  #result(name) {
    return this.#scoped((scope) => {
      const info = scope.put(new BigInt64Array(2));
      const ptr = this.#core._ncolor_result(this.#engine, scope.text(name), info, info + 8);
      if (!ptr) throw this.#error();
      const Type = TYPES[this.#view(Int32Array, info, 1)[0]];
      const values = this.#view(Type, ptr, Number(this.#view(BigInt64Array, info + 8, 1)[0]));
      return Type === BigInt64Array ? Float64Array.from(values, Number) : values.slice();
    });
  }

  #colored(n, pixels, tracked) {
    const found = { n, nConflicts: this.#number('n_conflicts'), nSoftViolations: this.#number('n_soft_violations'),
                    lut: this.#result('lut') };
    if (pixels) found.colors = pixels.read();
    if (tracked) {
      found.labels = this.#result('labels');
      found.colorsByLabel = this.#result('colors_by_label');
    }
    return found;
  }
}

/** True where the threaded build can run. Web pages need cross-origin isolation. */
export const threadsAvailable = () =>
  typeof SharedArrayBuffer !== 'undefined' && (globalThis.crossOriginIsolated ?? true);

/**
 * Load the module and start an engine. ``threads`` defaults to one per core up
 * to eight, past which most images get slower, or to one where threads are not
 * available. Calls block, so pages that color large images should do it in a
 * Worker.
 */
export async function createNcolor({ threads } = {}) {
  const wanted = threadsAvailable() ? threads ?? Math.min(globalThis.navigator?.hardwareConcurrency ?? 1, 8) : 1;
  return new Ncolor(await loadCore(wanted), wanted);
}
