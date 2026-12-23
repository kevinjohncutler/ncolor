// The GPU types come with TypeScript's "dom" library, or from @webgpu/types.
import type { ColorOptions, Ncolor, TrackedColoring } from './ncolor.js';

export interface GpuLabeler {
  /** The grown labels of the latest call, u32 per pixel. */
  readonly expanded: GPUBuffer;
  /** ``colors`` holds one u32 per label. The next call reuses it. */
  label(labels: GPUBuffer | ArrayBufferView & ArrayLike<number>,
        options?: ColorOptions & { previous?: ArrayLike<number> }): Promise<TrackedColoring & { colors: GPUBuffer }>;
  destroy(): void;
}

/** Prepare to color images of one shape, ``[height, width]``. */
export function createGpuLabeler(nc: Ncolor, device: GPUDevice, shape: readonly [number, number]): GpuLabeler;
