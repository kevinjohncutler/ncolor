/*
 * ncolor on WebGPU: color a 2D label image that already lives on the GPU.
 *
 *     import { createGpuLabeler } from './gpu.mjs';
 *     const gpu = createGpuLabeler(nc, device, [height, width]);
 *     const { colors, n } = await gpu.label(labelBuffer, { n: 6 });
 *
 * ``colors`` is a GPUBuffer of u32 indexed by label, ready for a shader:
 * ``colors[labels[pixel]]``. A label in several pieces keeps one
 * color, as in ``nc.label`` with ``split: false``, whose result this is.
 *
 * The per-pixel stages run here: growing the labels, clearing thin bridges,
 * and collecting the pairs that touch. The pairs, a few kilobytes, go to the
 * engine's ``colorContacts``, which does the rest. C++ does not compile to
 * WGSL, so these stages are a second implementation of expand_clean.hpp and of
 * the pair search in connect.hpp. js/test/gpu.mjs holds both to equal output.
 */

const SHADER = /* wgsl */ `
struct Setup { width: u32, height: u32, tableMask: u32, maxLabel: u32, maxPairs: u32 }
struct Counts { pairs: atomic<u32>, dropped: atomic<u32>, maxLabel: atomic<u32>, peeled: atomic<u32> }

@group(0) @binding(0) var<uniform> image: Setup;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> nearest: array<u32>;    // per pixel: column of the row's nearest label
@group(0) @binding(3) var<storage, read_write> filled: array<u32>;     // first the envelope stacks, then grown labels
@group(0) @binding(4) var<storage, read_write> cleaned: array<u32>;    // shares memory with nearest
@group(0) @binding(5) var<storage, read_write> peeling: array<atomic<u32>>;    // the same memory again
@group(0) @binding(6) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> pairs: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> counts: Counts;
@group(0) @binding(9) var<storage, read_write> present: array<atomic<u32>>;    // one bit per label in the input

const NONE = 0xffffffffu;

// ---- Grow labels: exact Euclidean distance, one axis at a time ----

// The nearest label within each row. Halfway goes to the right.
@compute @workgroup_size(64) fn rows(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= image.height) { return; }
  let row = id.x * image.width;
  var left = NONE;
  var next = 0u;    // first pixel not yet written
  for (var x = 0u; x < image.width; x++) {
    let label = labels[row + x];
    if (label == 0u) { continue; }
    if (label > image.maxLabel) { atomicMax(&counts.maxLabel, label); }
    else {
      let bit = 1u << (label & 31u);
      if ((atomicLoad(&present[label >> 5u]) & bit) == 0u) { atomicOr(&present[label >> 5u], bit); }
    }
    for (; next < x; next++) {
      nearest[row + next] = select(x, left, left != NONE && 2u * next < left + x);
    }
    nearest[row + x] = x;
    next = x + 1u;
    left = x;
  }
  for (; next < image.width; next++) { nearest[row + next] = left; }
}

// Squared distance from column x to the label its row offers.
fn offset(row: u32, x: u32) -> i32 {
  let d = i32(nearest[row * image.width + x]) - i32(x);
  return d * d;
}

// The nearest label over all rows. Each row offers a parabola, and the stack
// holds those on the lower envelope: the row in the high half of each entry
// and the first pixel where it wins in the low half. A tie goes to the lower
// row in the image. The stack and the result share a buffer: entry k starts at
// pixel k or later, so writing from the end never destroys an entry in use.
@compute @workgroup_size(64) fn columns(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  if (x >= image.width) { return; }
  let width = image.width;
  var depth = 0u;
  var top = 0u;
  var topOffset = 0;
  for (var y = 0u; y < image.height; y++) {
    if (nearest[y * width + x] == NONE) { continue; }
    let own = offset(y, x);
    var start = 0u;
    while (depth > 0u) {
      let row = i32(top >> 16u);
      let gain = i32(y * y) + own - row * row - topOffset;
      let span = 2 * (i32(y) - row);
      start = select(0u, u32((gain + span - 1) / span), gain > 0);
      if (start > (top & 0xffffu)) { break; }
      depth--;
      start = 0u;
      if (depth > 0u) {
        top = filled[(depth - 1u) * width + x];
        topOffset = offset(top >> 16u, x);
      }
    }
    if (start >= image.height) { continue; }
    top = (y << 16u) | start;
    topOffset = own;
    filled[depth * width + x] = top;
    depth++;
  }
  for (var y = image.height; y > 0u; y--) {
    let at = (y - 1u) * width + x;
    if (depth == 0u) { filled[at] = 0u; continue; }
    let row = (top >> 16u) * width;
    filled[at] = labels[row + nearest[row + x]];
    if ((top & 0xffffu) == y - 1u) {
      depth--;
      if (depth > 0u) { top = filled[(depth - 1u) * width + x]; }
    }
  }
}

// ---- Clear bridges and stubs one pixel wide, but no pixel of the input ----

fn grown(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0 || x >= i32(image.width) || y >= i32(image.height)) { return 0u; }
  return filled[u32(y) * image.width + u32(x)];
}

@compute @workgroup_size(8, 8) fn bridges(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= image.width || id.y >= image.height) { return; }
  let at = id.y * image.width + id.x;
  let label = filled[at];
  let x = i32(id.x);
  let y = i32(id.y);
  var keep = label != 0u;
  if (keep && labels[at] == 0u && image.width > 1u && image.height > 1u) {
    let across = u32(grown(x - 1, y) == label) + u32(grown(x + 1, y) == label);
    let down = u32(grown(x, y - 1) == label) + u32(grown(x, y + 1) == label);
    if (across + down < 2u) { keep = false; }
    else if ((across == 2u && down == 0u) || (down == 2u && across == 0u)) {
      keep = grown(x - 1, y - 1) == label || grown(x + 1, y - 1) == label ||
             grown(x - 1, y + 1) == label || grown(x + 1, y + 1) == label;
    }
  }
  cleaned[at] = select(0u, label, keep);
}

// Remove pixels with at most one neighbor of their label until none is left.
// Any order ends in the same place. Each removal follows its own trail, so the
// second pass finds only trails that met, and a pass that removes nothing
// shows the work is done.
@compute @workgroup_size(8, 8) fn peel(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= image.width || id.y >= image.height || image.width == 1u || image.height == 1u) { return; }
  let width = image.width;
  var x = id.x;
  var y = id.y;
  let label = atomicLoad(&peeling[y * width + x]);
  if (label == 0u) { return; }
  loop {
    let at = y * width + x;
    if (labels[at] != 0u) { return; }
    var neighbors = 0u;
    var next = vec2(x, y);
    if (x > 0u && atomicLoad(&peeling[at - 1u]) == label) { neighbors++; next = vec2(x - 1u, y); }
    if (x + 1u < width && atomicLoad(&peeling[at + 1u]) == label) { neighbors++; next = vec2(x + 1u, y); }
    if (y > 0u && atomicLoad(&peeling[at - width]) == label) { neighbors++; next = vec2(x, y - 1u); }
    if (y + 1u < image.height && atomicLoad(&peeling[at + width]) == label) { neighbors++; next = vec2(x, y + 1u); }
    if (neighbors > 1u) { return; }
    atomicStore(&peeling[at], 0u);
    atomicAdd(&counts.peeled, 1u);
    if (neighbors == 0u) { return; }
    x = next.x;
    y = next.y;
  }
}

// ---- Collect the pairs of labels that touch ----

// Half of the 5 by 5 window; the other half sees the same pairs in reverse.
// The first two are the faces, which must differ in color. The rest should.
const STEPS = 12u;
const FACES = 2u;
const steps = array<vec2<i32>, STEPS>(
  vec2(1, 0), vec2(0, 1),
  vec2(2, 0), vec2(-2, 1), vec2(-1, 1), vec2(1, 1), vec2(2, 1),
  vec2(-2, 2), vec2(-1, 2), vec2(0, 2), vec2(1, 2), vec2(2, 2));

fn neighbor(at: u32, step: u32) -> u32 {
  return cleaned[u32(i32(at) + steps[step].y * i32(image.width) + steps[step].x)];
}

// A hash table of pairs. A slot holds the place that first showed the pair,
// pixel and step, from which both labels can be read again, so one word is
// enough for labels of any size.
@compute @workgroup_size(8, 8) fn contacts(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= image.width || id.y >= image.height) { return; }
  let at = id.y * image.width + id.x;
  let label = cleaned[at];
  if (label == 0u) { return; }
  for (var step = 0u; step < STEPS; step++) {
    let to = vec2<i32>(id.xy) + steps[step];
    if (to.x < 0 || to.x >= i32(image.width) || to.y >= i32(image.height)) { continue; }
    let other = neighbor(at, step);
    if (other == 0u || other == label) { continue; }
    let low = min(label, other);
    let high = max(label, other);
    let entry = at * STEPS + step + 1u;
    var slot = (low * 0x9E3779B1u) ^ (high * 0x85EBCA77u) ^ u32(step < FACES);
    slot = (slot ^ (slot >> 15u)) * 0xC2B2AE3Du;
    slot ^= slot >> 13u;
    var tries = 0u;
    for (; tries < 128u; tries++) {
      slot &= image.tableMask;
      var seen = atomicLoad(&table[slot]);
      while (seen == 0u) {
        let claim = atomicCompareExchangeWeak(&table[slot], 0u, entry);
        seen = claim.old_value;
        if (claim.exchanged) { break; }
      }
      if (seen == 0u) { break; }
      let seenStep = (seen - 1u) % STEPS;
      if ((seenStep < FACES) == (step < FACES)) {
        let place = (seen - 1u) / STEPS;
        let a = cleaned[place];
        let b = neighbor(place, seenStep);
        if (min(a, b) == low && max(a, b) == high) { break; }
      }
      slot++;
    }
    if (tries == 128u) { atomicAdd(&counts.dropped, 1u); }
  }
}

// List the table's pairs. The top bit marks the ones that only should differ.
@compute @workgroup_size(64) fn list(@builtin(global_invocation_id) id: vec3<u32>) {
  for (var slot = id.x * 16u; slot < id.x * 16u + 16u && slot <= image.tableMask; slot++) {
    let seen = atomicLoad(&table[slot]);
    if (seen == 0u) { continue; }
    let step = (seen - 1u) % STEPS;
    let place = (seen - 1u) / STEPS;
    let at = atomicAdd(&counts.pairs, 1u);
    if (at < image.maxPairs) {
      pairs[at] = vec2(cleaned[place] | (u32(step >= FACES) << 31u), neighbor(place, step));
    }
  }
}
`;

const COUNT_BYTES = 16;
const nextPowerOfTwo = (v) => 2 ** Math.ceil(Math.log2(v));

class GpuLabeler {
  #nc; #device; #width; #height; #pipelines; #buffers = {}; #groups; #setup;
  #peelPasses = 3; #maxLabel = 0; #tableSize = 0;

  constructor(nc, device, [height, width]) {
    const pixels = height * width, { limits } = device;
    if (!(pixels > 0) || Math.max(width, height) > 23000 ||
        4 * pixels > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize))
      throw new RangeError(`ncolor: this device cannot hold a ${height} by ${width} image in one buffer`);
    this.#nc = nc;
    this.#device = device;
    [this.#height, this.#width] = [height, width];
    const module = device.createShaderModule({ code: SHADER });
    this.#pipelines = Object.fromEntries(
      ['rows', 'columns', 'bridges', 'peel', 'contacts', 'list'].map((entryPoint) =>
        [entryPoint, device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } })]));
    const { STORAGE, COPY_SRC, COPY_DST, UNIFORM } = GPUBufferUsage;
    this.#make('setup', 32, UNIFORM | COPY_DST);
    this.#make('labels', 4 * pixels, STORAGE | COPY_DST);
    this.#make('expanded', 4 * pixels, STORAGE | COPY_SRC);
    this.#make('filled', 4 * pixels, STORAGE);
    this.#make('counts', COUNT_BYTES, STORAGE | COPY_SRC | COPY_DST);
    this.#resize(4096);
  }

  /** The grown labels of the latest call: ``expandLabels`` with mode "clean". */
  get expanded() { return this.#buffers.expanded; }

  /**
   * Color an image given as a GPUBuffer of 32-bit labels (usage STORAGE) or a
   * typed array. Background is 0. Takes the options "n", "maxDepth", and
   * "previous"; ``nc.label`` has the rest. Returns what ``nc.label`` returns,
   * with ``colors`` a buffer of colors by label that the next call reuses.
   */
  async label(labels, options = {}) {
    for (const name of Object.keys(options))
      if (!['n', 'maxDepth', 'previous'].includes(name))
        throw new TypeError(`ncolor: the GPU path has no option '${name}'; use label()`);
    const onGpu = !ArrayBuffer.isView(labels);
    if (!onGpu) {
      if (labels.length !== this.#width * this.#height) throw new RangeError('ncolor: the image has another size');
      const words = labels instanceof Int32Array || labels instanceof Uint32Array ? labels : Uint32Array.from(labels, Number);
      this.#device.queue.writeBuffer(this.#buffers.labels, 0, words);
    }
    const found = await this.#contacts(onGpu ? labels : this.#buffers.labels);
    const { colorsByLabel, ...rest } = this.#nc.colorContacts(found.present, found.hard, found.soft, options);
    this.#device.queue.writeBuffer(this.#buffers.colors, 0, Uint32Array.from(colorsByLabel));
    return { ...rest, colorsByLabel, colors: this.#buffers.colors };
  }

  destroy() {
    for (const buffer of Object.values(this.#buffers)) buffer.destroy();
    this.#buffers = {};
  }

  #make(name, size, usage) {
    this.#buffers[name]?.destroy();
    this.#buffers[name] = this.#device.createBuffer({ size, usage });
    this.#groups = null;
  }

  // Make room for labels up to ``maxLabel`` and, in ``tableSize``, their pairs.
  // Images of cells have about three to five pairs per label.
  #resize(maxLabel, tableSize = nextPowerOfTwo(8 * maxLabel)) {
    const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage, { limits } = this.#device;
    // No image has more pairs than pixels times steps.
    this.#tableSize = Math.min(tableSize, nextPowerOfTwo(24 * this.#width * this.#height));
    this.#maxLabel = maxLabel;
    if (4 * this.#tableSize > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize))
      throw new RangeError('ncolor: too many touching pairs for this device; use label()');
    const bitmap = 4 * ((maxLabel >>> 5) + 1), pairs = 4 * this.#tableSize;
    this.#make('table', 4 * this.#tableSize, STORAGE | COPY_DST);
    this.#make('pairs', pairs, STORAGE | COPY_SRC);
    this.#make('present', bitmap, STORAGE | COPY_SRC | COPY_DST);
    this.#make('colors', 4 * (maxLabel + 1), STORAGE | COPY_SRC | COPY_DST);
    this.#make('result', COUNT_BYTES + bitmap + pairs, COPY_DST | MAP_READ);
    this.#setup = { bitmap, pairs };
    this.#device.queue.writeBuffer(this.#buffers.setup, 0,
      new Uint32Array([this.#width, this.#height, this.#tableSize - 1, maxLabel, pairs / 8]));
  }

  #bind(labels) {
    if (this.#groups?.labels === labels) return this.#groups;
    const b = this.#buffers;
    const all = [b.setup, labels, b.expanded, b.filled, b.expanded, b.expanded, b.table, b.pairs, b.counts, b.present];
    const uses = { rows: [0, 1, 2, 8, 9], columns: [0, 1, 2, 3], bridges: [0, 1, 3, 4], peel: [0, 1, 5, 8],
                   contacts: [0, 4, 6, 8], list: [0, 4, 6, 7, 8] };
    this.#groups = { labels };
    for (const [name, bindings] of Object.entries(uses))
      this.#groups[name] = this.#device.createBindGroup({
        layout: this.#pipelines[name].getBindGroupLayout(0),
        entries: bindings.map((binding) => ({ binding, resource: { buffer: all[binding] } })) });
    return this.#groups;
  }

  // Run the per-pixel stages, again with more room when something ran out.
  async #contacts(labels) {
    for (;;) {
      const { bitmap, pairs } = this.#setup, b = this.#buffers, groups = this.#bind(labels);
      const encoder = this.#device.createCommandEncoder();
      for (const name of ['table', 'counts', 'present']) encoder.clearBuffer(b[name]);
      const run = (stages) => {
        const pass = encoder.beginComputePass();
        for (const [name, ...size] of stages) {
          pass.setPipeline(this.#pipelines[name]);
          pass.setBindGroup(0, groups[name]);
          pass.dispatchWorkgroups(...size);
        }
        pass.end();
      };
      const tiles = [Math.ceil(this.#width / 8), Math.ceil(this.#height / 8)];
      run([['rows', Math.ceil(this.#height / 64)], ['columns', Math.ceil(this.#width / 64)], ['bridges', ...tiles],
           ...Array(this.#peelPasses - 1).fill(['peel', ...tiles])]);
      encoder.clearBuffer(b.counts, 12, 4);    // so that ``peeled`` counts the last pass alone
      run([['peel', ...tiles], ['contacts', ...tiles], ['list', Math.ceil(this.#tableSize / 1024)]]);
      encoder.copyBufferToBuffer(b.counts, 0, b.result, 0, COUNT_BYTES);
      encoder.copyBufferToBuffer(b.present, 0, b.result, COUNT_BYTES, bitmap);
      encoder.copyBufferToBuffer(b.pairs, 0, b.result, COUNT_BYTES + bitmap, pairs);
      this.#device.queue.submit([encoder.finish()]);
      await b.result.mapAsync(GPUMapMode.READ);
      const data = b.result.getMappedRange();
      const [count, dropped, maxLabel, peeled] = new Uint32Array(data, 0, 4);
      const retry = maxLabel || dropped || 8 * count > pairs || peeled;
      const found = retry ? null : {
        present: listBits(new Uint32Array(data, COUNT_BYTES, bitmap / 4)),
        ...splitPairs(new Int32Array(data, COUNT_BYTES + bitmap, 2 * count)),
      };
      b.result.unmap();
      if (found) return found;
      if (maxLabel > 2 ** 28) throw new RangeError('ncolor: labels must be 0 for background, or small positive numbers');
      if (peeled) this.#peelPasses *= 2;
      if (maxLabel) this.#resize(Math.ceil(1.25 * maxLabel));
      else if (dropped || 8 * count > pairs) this.#resize(this.#maxLabel, 4 * this.#tableSize);
    }
  }
}

function listBits(words) {
  const found = [];
  words.forEach((word, i) => {
    for (; word; word &= word - 1) found.push(32 * i + 31 - Math.clz32(word & -word));
  });
  return Int32Array.from(found);
}

function splitPairs(pairs) {
  const hard = new Int32Array(pairs.length), soft = new Int32Array(pairs.length);
  let nHard = 0, nSoft = 0;
  for (let i = 0; i < pairs.length; i += 2) {
    const [a, b] = [pairs[i], pairs[i + 1]];
    if (a < 0) { soft[nSoft++] = a & 0x7fffffff; soft[nSoft++] = b; }
    else { hard[nHard++] = a; hard[nHard++] = b; }
  }
  return { hard: hard.subarray(0, nHard), soft: soft.subarray(0, nSoft) };
}

/** Prepare to color images of one shape, ``[height, width]``. */
export const createGpuLabeler = (nc, device, shape) => new GpuLabeler(nc, device, shape);
