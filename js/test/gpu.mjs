// The WebGPU path against the engine, bit for bit: grown labels, colors,
// color count, conflicts, and soft violations. Runs in a page (gpu.html) or
// in any runtime that has navigator.gpu.
import { createNcolor } from '../ncolor.mjs';
import { createGpuLabeler } from '../gpu.mjs';

// Repeatable random numbers.
const random = (seed) => () => {
  seed = (seed + 0x6D2B79F5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};

/** Test images: name, [height, width], labels. `nc` is an engine. */
export function* images(nc) {
  const make = (seed, height, width, fill) => {
    const r = random(seed), out = new Int32Array(height * width);
    fill(out, r, height, width);
    return [[height, width], out];
  };
  const seeds = (count) => (out, r) => {
    for (let i = 1; i <= count; i++) out[Math.floor(r() * out.length)] = i;
  };
  // Round cells. A pixel goes to the cell it is deepest inside of, so none is cut in two.
  const disks = (count, radius) => (out, r, h, w) => {
    const best = new Float64Array(out.length);
    for (let i = 1; i <= count; i++) {
      const cy = r() * h, cx = r() * w, s = radius * (0.5 + r());
      for (let y = Math.max(0, Math.ceil(cy - s)); y < Math.min(h, cy + s); y++)
        for (let x = Math.max(0, Math.ceil(cx - s)); x < Math.min(w, cx + s); x++)
        {
          const at = y * w + x, depth = s * s - (y - cy) ** 2 - (x - cx) ** 2;
          if (depth > best[at]) { best[at] = depth; out[at] = i; }
        }
    }
    // The tip of a thin cell can come off when drawn in pixels.
    const { pieces } = nc.splitLabels(out, [h, w]);
    const present = new Set(out).size - (out.includes(0) ? 1 : 0);
    for (let i = 0; i < out.length; i++) if (pieces[i] > present) out[i] = 0;
  };
  // Every pixel by itself, with labels in as many pieces as there can be.
  const noise = (labels, density) => (out, r) => {
    for (let i = 0; i < out.length; i++) if (r() < density) out[i] = 1 + Math.floor(r() * labels);
  };
  // One-pixel lines, which leave long spurs and bridges to clear. A line ends where it meets another.
  const lines = (count) => (out, r, h, w) => {
    for (let i = 1; i <= count; i++) {
      let y = Math.floor(r() * h), x = Math.floor(r() * w);
      const [dy, dx] = [[0, 1], [1, 0], [1, 1], [1, -1]][Math.floor(r() * 4)];
      for (let k = r() * 0.8 * Math.min(h, w); k > 0 && y >= 0 && y < h && x >= 0 && x < w && !out[y * w + x]; k--, y += dy, x += dx)
        out[y * w + x] = i;
    }
  };
  const spread = (fill, factor) => (out, r, h, w) => {
    fill(out, r, h, w);
    for (let i = 0; i < out.length; i++) out[i] *= factor;
  };
  // The two ways a label gets several pieces: cells that share it, and gaps through a cell.
  const shared = (fill, labels) => (out, r, h, w) => {
    fill(out, r, h, w);
    for (let i = 0; i < out.length; i++) if (out[i]) out[i] = 1 + out[i] % labels;
  };
  const gaps = (fill) => (out, r, h, w) => {
    fill(out, r, h, w);
    for (let y = 3; y < h; y += 7) out.fill(0, y * w, (y + 1) * w);
  };
  const shapes = [[1, 1], [1, 17], [23, 1], [2, 2], [2, 31], [3, 3], [5, 64], [64, 5], [33, 47], [65, 129], [200, 150]];
  let seed = 0;
  for (const [h, w] of shapes) {
    const px = h * w;
    for (const [name, fill] of [['points', seeds(Math.ceil(px / 40))], ['few points', seeds(3)],
        ['disks', disks(Math.ceil(px / 90), 5)], ['shared labels', shared(disks(Math.ceil(px / 90), 5), 6)],
        ['gaps', gaps(disks(Math.ceil(px / 90), 5))], ['noise', noise(6, 0.5)], ['shuffled pixels', (out) => { for (let i = 0; i < out.length; i++) out[i] = 1 + (i + 1) * 48271 % 99991; }],
        ['lines', lines(Math.ceil(px / 150) + 1)], ['spread labels', spread(seeds(Math.ceil(px / 60)), 1009)]])
      yield [name, ...make(++seed, h, w, fill)];
  }
  yield ['empty', [20, 30], new Int32Array(600)];
  yield ['one cell', [20, 30], new Int32Array(600).fill(7)];
  yield ['every pixel a cell', [90, 110], Int32Array.from({ length: 9900 }, (_, i) => i + 1)];
  // Bricks of 2 by 2 pixels: five pairs for each label, more than the first
  // table has room for.
  yield ['bricks', [128, 126], Int32Array.from({ length: 128 * 126 }, (_, i) => {
    const y = Math.floor(i / 252), x = i % 126 + y % 2;
    return y * 64 + (x >> 1) + 1;
  })];
  yield ['cells', ...make(900, 1024, 1024, disks(3300, 9))];
  yield ['wide', ...make(901, 300, 2100, seeds(900))];
  yield ['tall', ...make(902, 2100, 300, seeds(900))];
}

const read = async (device, buffer, length) => {
  const copy = device.createBuffer({ size: 4 * length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, copy, 0, 4 * length);
  device.queue.submit([encoder.finish()]);
  await copy.mapAsync(GPUMapMode.READ);
  const out = new Int32Array(copy.getMappedRange()).slice();
  copy.destroy();
  return out;
};

const differ = (a, b) => (a.length === b.length ? a.reduce((n, v, i) => n + (v !== b[i]), 0) : Infinity);

/** Returns the number of failures. */
export async function run(log) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('no WebGPU here');
  const device = await adapter.requestDevice();
  let failed = 0, count = 0, gpuErrors = 0;
  device.addEventListener('uncapturederror', (e) => { gpuErrors++; log(`GPU ERROR ${e.error.message}`); });
  const nc = await createNcolor({ threads: 1 });
  for (const [name, shape, labels] of images(nc)) {
    const gpu = createGpuLabeler(nc, device, shape);
    for (const n of [4, 6]) {
      const want = nc.label(labels, shape, { n, trackLabels: true });
      const got = await gpu.label(labels, { n });
      const grown = await read(device, gpu.expanded, labels.length);
      const onGpu = Uint8Array.from(await read(device, got.colors, got.colorsByLabel.length));
      const wrong = {
        grown: differ(grown, nc.expandLabels(labels, shape, { mode: 'clean' })),
        colors: differ(got.colorsByLabel, want.colorsByLabel),
        buffer: differ(onGpu, got.colorsByLabel),
        n: +(got.n !== want.n), conflicts: +(got.nConflicts !== want.nConflicts),
        soft: +(got.nSoftViolations !== want.nSoftViolations),
      };
      const text = Object.entries(wrong).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(', ');
      count++;
      if (text) { failed++; log(`${name} ${shape} n=${n}: ${text}`); }
    }
    gpu.destroy();
  }
  nc.free();
  log(`${count} GPU comparisons: ${failed || gpuErrors ? `${failed} FAILED, ${gpuErrors} GPU errors` : 'all match'}`);
  return failed + gpuErrors;
}
