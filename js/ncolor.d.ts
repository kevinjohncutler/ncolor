/** An image: a typed array with the last axis fastest, or nested arrays. */
export type Image =
  | Uint8Array | Uint8ClampedArray | Uint16Array | Uint32Array | BigUint64Array
  | Int8Array | Int16Array | Int32Array | BigInt64Array | Float32Array | Float64Array
  | NestedNumbers;
export type NestedNumbers = ReadonlyArray<number | boolean | NestedNumbers>;
/** Extents of an image, slowest axis first. Nested arrays need none. */
export type Shape = ReadonlyArray<number> | null | undefined;
/** Pairs, nested or flat: [[a, b], [c, d]] or [a, b, c, d]. */
export type Pairs = Int32Array | Uint32Array | NestedNumbers;

export interface ColorOptions {
  /** Colors to aim for, 1 to 255. Grows when the image needs more. Default 4. */
  n?: number;
  /** 1 allows no more colors than ``n`` or a clique needs. Anything larger allows as many as necessary. */
  maxDepth?: number;
}
export interface OutputOptions {
  /** False skips the image and computes only the tables. */
  image?: boolean;
  /** Reuse this array for the image. */
  out?: Uint8Array;
}

/** Options that decide which cells count as neighbors. Defaults as in Python. */
export interface ContactOptions {
  conn?: number;
  expand?: boolean;
  expandMode?: 'clean' | 'standard';
  /** Axes labels grow along, default all. Contacts still count along every axis. */
  expandAxes?: Axes;
  /** Or the axes they do not grow along, such as 0 for a movie with time first. */
  expandExcludeAxes?: Axes;
  formatInput?: boolean;
  p?: 1 | 2;
  wrap?: boolean;
  firstSeen?: boolean;
  connectRadius?: number;
  minContact?: number;
  softConn?: number;
  softRadius?: number;
  extraEdges?: Pairs;
  softExtraEdges?: Pairs;
  weightObjective?: number | string;
  weightMode?: string;
  cleanMask?: boolean;
  /** Color separate pieces of a label as separate cells. Default true. */
  split?: boolean;
  despurIters?: number;
  despurRemoveThin?: boolean;
}
export interface LabelOptions extends ColorOptions, OutputOptions, ContactOptions {
  /** Perceptual distance between colors, (n + 1) by (n + 1). */
  deTable?: ArrayLike<number>;
  /** Also return ``labels`` and ``colorsByLabel``. */
  trackLabels?: boolean;
  /** An earlier ``colorsByLabel``. Cells keep those colors where possible. */
  previous?: ArrayLike<number>;
}

export interface Coloring {
  /** Colors used. */
  n: number;
  /** Neighbors sharing a color. Not 0 when ``maxDepth`` is 1 and more colors are needed, or above 255 colors. */
  nConflicts: number;
  /** Nearly touching cells sharing a color. */
  nSoftViolations: number;
  /**
   * Color of each cell by compact number 1..N. Entry 0 is 0. Further pieces of a
   * label are cells of their own, numbered after the labels as in ``splitLabels``,
   * unless ``split`` is false or the call goes by label (``trackLabels``,
   * ``previous``, explicit edges, or no image).
   */
  lut: Uint8Array;
}
export interface ImageColoring extends Coloring { colors: Uint8Array }
export interface TrackedColoring extends Coloring {
  /** The image's own label for each compact number. Entry 0 is 0. Rounded beyond 2^53. */
  labels: Float64Array;
  /** Color by the image's own label. */
  colorsByLabel: Uint8Array;
}

export interface PreparedLabels {
  readonly shape: number[];
  /** Cells to color. Separate pieces of a label count, unless ``split`` is false. */
  readonly nLabels: number;
  color(options?: ColorOptions & OutputOptions & { deTable?: ArrayLike<number> }): ImageColoring;
  /** Release the snapshot's memory. */
  free(): void;
}

export interface Csr { indptr: ArrayLike<number>; indices: ArrayLike<number> }
export interface Metric { p?: 1 | 2; wrap?: boolean }
/** One axis or several. Negative numbers count from the last axis. */
export type Axes = number | ReadonlyArray<number> | Int32Array;
/** Give ``axes`` to grow along or ``excludeAxes`` to leave out, not both. */
export interface Growth extends Metric {
  axes?: Axes;
  /** Each slice along these axes is expanded on its own. */
  excludeAxes?: Axes;
}

export interface Ncolor {
  readonly threads: number;
  releaseBuffers(): void;
  /** Stop the threads. The object cannot be used afterwards. */
  free(): void;

  label(labels: Image, shape?: Shape, options?: LabelOptions): ImageColoring & Partial<TrackedColoring>;
  prepareLabels(labels: Image, shape?: Shape, options?: ContactOptions): PreparedLabels;
  colorGraph(edges: Pairs, options?: ColorOptions & {
    nVertices?: number; softEdges?: Pairs; previous?: ArrayLike<number>; out?: Uint8Array }): ImageColoring;
  colorContacts(labels: ArrayLike<number>, hard: Pairs, soft?: Pairs,
    options?: ColorOptions & { previous?: ArrayLike<number> }): TrackedColoring;

  connect(labels: Image, shape?: Shape, options?: { conn?: number; wrap?: boolean }): Int32Array;
  formatLabels(labels: Image, shape?: Shape, options?: {
    clean?: boolean; minArea?: number; despur?: boolean; background?: number; ignore?: boolean;
    firstSeen?: boolean; out?: Int32Array;
  }): { labels: Int32Array; nLabels: number; nRemoved: number; hadDisjoint: boolean };
  expandLabels(labels: Image, shape?: Shape,
    options?: Growth & { mode?: 'standard' | 'clean'; out?: Int32Array }): Int32Array;
  expandWithDistance(labels: Image, shape?: Shape, options?: Growth): { labels: Int32Array; distance: Float64Array };
  connectedComponents(image: Image, shape?: Shape, options?: { conn?: number; perLabel?: boolean; out?: Int32Array }):
    { labels: Int32Array; n: number; sourceLabels?: Int32Array };
  /** ``sourceLabels`` holds the label of each piece, rounded beyond 2^53. */
  splitLabels(labels: Image, shape?: Shape, options?: { wrap?: boolean; out?: Int32Array }):
    { pieces: Int32Array; n: number; sourceLabels: Float64Array };
  regionprops(labels: Image, shape?: Shape, options?: { nLabels?: number }): {
    nLabels: number; area: Float64Array; bboxMin: Float64Array; bboxMax: Float64Array; centroid: Float64Array };
  deleteSpurs(image: Image, shape?: Shape, options?: {
    kind?: 'auto' | 'binary' | 'labels'; mode?: 'cardinal' | 'total'; holeThreshold?: number; threshold?: number;
    maxIter?: number; maxIters?: number; removeThin?: boolean; out?: Int32Array;
  }): { image: Int32Array; isMask: boolean; nRemoved?: number };

  classDistance(labels: Image, shape: Shape, classOf: ArrayLike<number>, nClasses: number, options?: Metric): Float64Array;
  labelDistances(labels: Image, shape: Shape, nLabels: number, options?: Metric): Float64Array;

  twoHop(indptr: ArrayLike<number>, indices: ArrayLike<number>): { indptr: Int32Array; indices: Int32Array };
  symmetricGraph(u: ArrayLike<number>, v: ArrayLike<number>, w: ArrayLike<number>, nVertices: number):
    { indptr: Int32Array; indices: Int32Array; weights: Float64Array };
  anneal(colors: ArrayLike<number>, graph: Csr, twoHop: Csr, penalty: Csr & { weights: ArrayLike<number> },
    options?: Record<string, number>): { colors: Uint8Array; loss: number };
}

/** True where the threaded build can run. Web pages need cross-origin isolation. */
export function threadsAvailable(): boolean;
/** Load the module and start an engine. */
export function createNcolor(options?: { threads?: number }): Promise<Ncolor>;
