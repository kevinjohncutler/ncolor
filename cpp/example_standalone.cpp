// The ncolor pipeline from C++ alone: no Python, no numpy.
//
//   c++ -std=c++17 -O3 -pthread -march=native -I. example_standalone.cpp -o example_standalone
//   ./example_standalone
//
// Labels the blobs of a mask, colors them, and checks the result. These are
// the classes that the Python, C, and JavaScript interfaces wrap.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "engine.hpp"

int main() {
    using namespace ncolor_cpp;
    const std::vector<int64_t> shape{256, 256};
    std::vector<uint8_t> mask(256 * 256, 0);
    for (int64_t y = 0; y < 256; ++y)
        for (int64_t x = 0; x < 256; ++x)
            mask[y * 256 + x] = y % 24 >= 8 && x % 24 >= 8;

    ExpandEngine tools(/*n_threads=*/4);
    std::vector<int32_t> labels(mask.size());
    const int32_t n_cells = tools.connected_components({mask.data(), DType::U8, shape}, labels.data());

    // Every option has the default the Python function documents.
    Solver solver(/*n_threads=*/4);
    LabelOptions options;
    options.n_colors = 4;
    std::vector<uint8_t> colors(mask.size());
    const int n_used = solver.label({labels.data(), DType::I32, shape}, options, colors.data());

    std::printf("%d cells, colored with %d colors, %d conflicts\n", n_cells, n_used, solver.last_n_conflicts());
    return solver.last_n_conflicts() == 0 && n_used <= 4 ? 0 : 1;
}
