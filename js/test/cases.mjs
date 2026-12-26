// Replays the calls recorded by tests/interface_cases.py, whose answers came
// from the Python package, and compares every array byte for byte.
//
//   node js/test/cases.mjs FOLDER [threads] [path of the module]
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [folder, threads = '1', module = new URL('../ncolor.mjs', import.meta.url).pathname] = process.argv.slice(2);
const { createNcolor } = await import(pathToFileURL(resolve(module)));

const TYPES = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, uint64: BigUint64Array,
                int8: Int8Array, int16: Int16Array, int32: Int32Array, int64: BigInt64Array,
                float32: Float32Array, float64: Float64Array };
const blob = readFileSync(`${folder}/cases.bin`);
const cases = JSON.parse(readFileSync(`${folder}/cases.json`));
const decode = (v) => {
  if (v?.dtype === undefined) return v;
  const Type = TYPES[v.dtype], count = v.shape.reduce((a, b) => a * b, 1);
  const bytes = blob.subarray(v.at, v.at + count * Type.BYTES_PER_ELEMENT);
  return new Type(new Uint8Array(bytes).buffer);
};
const camel = (name) => name.replace(/_([a-z])/g, (_, c) => c.toUpperCase());

const nc = await createNcolor({ threads: Number(threads) });
if (nc.threads !== Number(threads)) throw new Error(`asked for ${threads} threads, got ${nc.threads}`);

const special = {
  prepareLabels: ([image, n], options, shape) => {
    const prepared = nc.prepareLabels(image, shape, options);
    const found = { ...prepared.color({ n }), nLabels: prepared.nLabels };
    prepared.free();
    return found;
  },
  colorGraph: ([edges, nVertices], options) => nc.colorGraph(edges, { nVertices, ...options }),
  symmetricGraph: (args) => nc.symmetricGraph(...args),
  twoHop: (args) => nc.twoHop(...args),
  anneal: ([colors, indptr, indices, hopIndptr, hopIndices, weights], options) =>
    nc.anneal(colors, { indptr, indices }, { indptr: hopIndptr, indices: hopIndices },
              { indptr, indices, weights }, options),
};

const same = (got, want) => {
  if (!ArrayBuffer.isView(want)) return Object.is(got, want);
  return got?.length === want.length && want.every((v, i) => Object.is(got[i], typeof v === 'bigint' ? Number(v) : v));
};
let failed = 0;
for (const { tool, args, options, expected } of cases) {
  const inputs = args.map(decode);
  const set = Object.fromEntries(Object.entries(options).map(([k, v]) => [camel(k), decode(v)]));
  let found;
  try {
    found = special[tool] ? special[tool](inputs, set, args[0].shape)
      : nc[tool](inputs[0], args[0].shape, ...inputs.slice(1), set);
  } catch (e) { found = { error: String(e) }; }
  if (ArrayBuffer.isView(found)) found = { value: found };
  const wrong = Object.keys(expected).filter((k) => !same(found[k], decode(expected[k])));
  if (wrong.length) {
    failed++;
    console.log(`${tool} ${args[0].dtype} [${args[0].shape}] ${JSON.stringify(options)}: ${found.error ?? wrong}`);
  }
}

// What the recorded calls cannot show.
const check = (name, ok) => { if (!ok) { failed++; console.log(`failed: ${name}`); } };
const throws = (body, pattern) => { try { body(); return false; } catch (e) { return pattern.test(e.message); } };
check('nested arrays need no shape', nc.label([[1, 1, 0], [0, 2, 2]]).colors.length === 6);
check('unknown options are refused', throws(() => nc.label([[1]], null, { colour: 3 }), /unknown option 'colour'/));
check('engine errors come through', throws(() => nc.label([[1, 2]], null, { n: 0 }), /number of colors/));
check('axes take a number or an array', (() => {
  const movie = [[[1, 0, 0]], [[0, 0, 0]], [[0, 0, 2]]];
  return nc.expandLabels(movie, null, { excludeAxes: 0 }).join() === '1,1,1,0,0,0,2,2,2' &&
    nc.expandLabels(movie, null, { axes: [-1] }).join() === '1,1,1,0,0,0,2,2,2' &&
    nc.expandLabels(movie, null, { axes: [] }).join() === '1,0,0,0,0,0,0,0,2';
})());
check('axes are checked', throws(() => nc.label([[1, 2]], null, { expandAxes: 2 }), /axis 2 is out of range/));
check('shapes are checked', throws(() => nc.label(new Int32Array(6), [2, 2]), /does not match/));
check('out is filled and returned', (() => {
  const out = new Uint8Array(6);
  return nc.label(new Int32Array([1, 1, 0, 0, 2, 2]), [2, 3], { out }).colors === out && out.some((v) => v);
})());
check('labels are tracked', (() => {
  const { labels, colorsByLabel, lut } = nc.label([[7, 7, 0], [0, 40, 40]], null, { trackLabels: true });
  return labels.join() === '0,7,40' && colorsByLabel[7] === lut[1] && colorsByLabel[40] === lut[2];
})());
nc.releaseBuffers();
check('works after releaseBuffers', nc.label([[1, 2]]).n > 0);
nc.free();
check('refuses after free', throws(() => nc.label([[1, 2]]), /freed/));
console.log(`${cases.length} cases, ${threads} thread(s): ${failed ? `${failed} FAILED` : 'all match'}`);
process.exitCode = failed ? 1 : 0;
