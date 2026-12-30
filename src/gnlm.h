#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace gnlm {
// Image uses a 2D rolling sum. The 3D G0 kernels slide in y and z,
// G4 splits sums into a suffix and a prefix (patch widths 7, 9, 11).
// K reads the input directly, R stages it when possible, C also merges
// common rows for widths 9 and 11. Explicit tile modes require column order.
enum class Mode { OS, RS1, RS2, RS3, Prefix, Prefix32, Group, Auto, Image, G0K, G0R, G4K, G4R, G4C };
inline constexpr const char* names[]{"os",   "rs1",   "rs2", "rs3", "prefix", "prefix32", "group",
                                     "auto", "image", "g0k", "g0r", "g4k",    "g4r",      "g4c"};
struct Config {
    int width, height, depth;
    int search = 11, patch = 7;
    float h = 10;
    Mode mode = Mode::Auto;
    bool column_first = true;
    bool volume = true;
};
void validate(Config c);
// Separate, contiguous device buffers. Input has (search+patch-2)/2
// samples of padding per side on each spatial axis. Output has no halo.
void launch(const uint8_t* padded, float* output, Config c, cudaStream_t stream = nullptr);
void check(cudaError_t status);
} // namespace gnlm
