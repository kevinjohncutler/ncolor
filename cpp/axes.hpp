/*
 * axes.hpp: which axes labels grow along.
 *
 * Expansion can leave axes out, for example the time axis of a movie. Every
 * slice along those axes is then expanded on its own. The kernels take the
 * image with all left-out axes folded into one leading axis, and sweep only
 * the axes after it. When the left-out axes already come first, that is the
 * image as it lies in memory. Otherwise SliceLayout lists the block transposes
 * that move them there and, read backwards, back again.
 */

#ifndef NCOLOR_AXES_HPP
#define NCOLOR_AXES_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ncolor_cpp {

// ``shape`` without its unit axes, which add no distance. The first
// ``first_axis`` axes stay, and one swept axis stays even if all are units.
inline std::vector<int64_t> active_shape(const std::vector<int64_t>& shape, int first_axis = 0) {
    std::vector<int64_t> active(shape.begin(), shape.begin() + first_axis);
    for (size_t d = static_cast<size_t>(first_axis); d < shape.size(); ++d)
        if (shape[d] != 1) active.push_back(shape[d]);
    if (active.size() == static_cast<size_t>(first_axis)) active.push_back(1);
    return active;
}

// The axes to grow along as a caller names them: a list to use, or a list to
// leave out, but not both. Negative numbers count from the end. Neither one
// means every axis; an empty list to use means none.
struct AxisChoice {
    struct List {
        std::vector<int64_t> axes;
        bool given = false;
    };
    List only, except;

    // One flag per axis, true where labels grow. The names are for messages.
    std::vector<bool> resolve(int ndim, const char* only_name, const char* except_name) const {
        if (only.given && except.given)
            throw std::invalid_argument(std::string("give ") + only_name + " or " + except_name + ", not both");
        const List& list = only.given ? only : except;
        const std::string name = only.given ? only_name : except_name;
        std::vector<bool> named(static_cast<size_t>(ndim), false);
        for (int64_t axis : list.axes) {
            if (axis < -ndim || axis >= ndim)
                throw std::invalid_argument(name + ": axis " + std::to_string(axis) +
                    " is out of range for an image with " + std::to_string(ndim) + " dimensions");
            const size_t d = static_cast<size_t>(axis < 0 ? axis + ndim : axis);
            if (named[d]) throw std::invalid_argument(name + ": axis " + std::to_string(axis) + " is repeated");
            named[d] = true;
        }
        if (!only.given) named.flip();
        return named;
    }
};

// The image as the sweeps see it.
struct SliceLayout {
    std::vector<int64_t> shape;
    int first_axis = 0;       // 1 when shape[0] counts independent slices
    // Each entry views the image as (A, B, C) and swaps B with C.
    std::vector<std::array<int64_t, 3>> swaps;

    // Every axis is swept.
    explicit SliceLayout(const std::vector<int64_t>& image) : shape(image) {}

    SliceLayout(const std::vector<int64_t>& image, const std::vector<bool>& grow) : shape(image) {
        // Consecutive axes of one kind move as a block.
        struct Block { int64_t extent; bool grow; };
        std::vector<Block> blocks;
        std::vector<int64_t> swept;
        for (size_t d = 0; d < image.size(); ++d) {
            if (image[d] == 1) continue;
            if (grow[d]) swept.push_back(image[d]);
            if (!blocks.empty() && blocks.back().grow == grow[d]) blocks.back().extent *= image[d];
            else blocks.push_back({image[d], grow[d]});
        }
        if (std::all_of(blocks.begin(), blocks.end(), [](const Block& b) { return b.grow; })) return;

        int64_t slices = 1, passed = 1;   // extents of the two kinds so far
        for (size_t i = 0; i < blocks.size(); ++i) {
            const int64_t extent = blocks[i].extent;
            if (blocks[i].grow) { passed *= extent; continue; }
            if (passed != 1) {
                int64_t rest = 1;
                for (size_t j = i + 1; j < blocks.size(); ++j) rest *= blocks[j].extent;
                // What follows the block moves along with it, and the second
                // swap puts that back to keep the swept axes in order.
                swaps.push_back({slices, passed, extent * rest});
                if (rest != 1) swaps.push_back({slices * extent, rest, passed});
            }
            slices *= extent;
        }
        if (swept.empty()) swept.push_back(1);
        first_axis = 1;
        shape = std::move(swept);
        shape.insert(shape.begin(), slices);
    }

    int64_t slices() const { return first_axis ? shape[0] : 1; }
    std::vector<int64_t> slice_shape() const { return {shape.begin() + first_axis, shape.end()}; }
};

}  // namespace ncolor_cpp

#endif  // NCOLOR_AXES_HPP
