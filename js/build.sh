#!/usr/bin/env bash
# Compile the engine to WebAssembly. Needs Emscripten (em++) on the PATH.
#
#   js/build.sh [output folder]      default: js/dist
#
#   core.mjs, core.wasm                   one thread, works in every page
#   core-threads.mjs, core-threads.wasm   threads, needs cross-origin isolation
#   ncolor.standalone.mjs                 one thread, everything in one file,
#                                         GPU path included
#   example.html                          the example page with that file inside,
#                                         which opens from disk without a server
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/dist}
mkdir -p "$out"

# Left alone, the vectorizer handles 4 pixels at a time even when it writes
# bytes, and never interleaves. With link-time optimization the code is
# generated at the link, so the options go there as well.
vectorize=(-mllvm -vectorizer-maximize-bandwidth -mllvm -force-vector-interleave=2
           -Wl,-mllvm,-vectorizer-maximize-bandwidth -Wl,-mllvm,-force-vector-interleave=2)

build() {
    em++ -std=c++17 -O3 -flto -msimd128 -msse4.1 -fwasm-exceptions "${vectorize[@]}" \
        -I "$here/../cpp" "$here/../cpp/ncolor_c.cpp" \
        -sMODULARIZE -sEXPORT_ES6 -sEXPORT_NAME=createCore -sENVIRONMENT=web,worker,node -sFILESYSTEM=0 \
        -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=1MB \
        -sEXPORTED_FUNCTIONS=_malloc,_free "$@"
}

# The three are independent, so build them side by side.
build -sEXPORTED_RUNTIME_METHODS=wasmMemory -o "$out/core.mjs" & one=$!
# The default allocator has one lock for all threads, which made 8 threads
# slower than 4 on small images.
build -sEXPORTED_RUNTIME_METHODS=wasmMemory,PThread -pthread -Wno-pthreads-mem-growth -sMALLOC=mimalloc \
      -sPTHREAD_POOL_SIZE='Module["workers"]' -sPTHREAD_POOL_SIZE_STRICT=2 -o "$out/core-threads.mjs" & two=$!
build -sEXPORTED_RUNTIME_METHODS=wasmMemory -sSINGLE_FILE -o "$out/core-single.mjs" & three=$!
wait $one; wait $two; wait $three

# The standalone file is that module followed by the wrapper.
{
    sed 's/^export default createCore;*$//' "$out/core-single.mjs"
    echo 'const loadCore = () => createCore();'
    sed '/^import .* from /d' "$here/ncolor.mjs"
    cat "$here/gpu.mjs"
} > "$out/ncolor.standalone.mjs"
rm "$out/core-single.mjs"
sed -e "/^import .*standalone.mjs';\$/{r $out/ncolor.standalone.mjs" -e 'd;}' "$here/example.html" > "$out/example.html"
