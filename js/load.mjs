// Starts the WebAssembly build that matches the thread count. The standalone
// file built by build.sh has its own version of this function.
export async function loadCore(threads) {
  if (threads > 1) {
    const { default: createCore } = await import('./dist/core-threads.mjs');
    return createCore({ workers: threads - 1 });
  }
  const { default: createCore } = await import('./dist/core.mjs');
  return createCore();
}
