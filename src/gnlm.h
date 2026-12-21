#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace gnlm {
enum class Mode { OS, RS1, RS2, RS3, Prefix, Prefix32, Group };
inline constexpr const char* names[]{"os", "rs1", "rs2", "rs3", "prefix", "prefix32", "group"};
struct Config {
    int width, height, depth;
    int search = 11, patch = 7;
    float h = 10;
    Mode mode = Mode::OS;
    bool column_first = true;
    bool volume = true;
};
void validate(Config c);
void launch(const uint8_t* padded, float* output, Config c, cudaStream_t stream = nullptr);
void check(cudaError_t status);
} // namespace gnlm
