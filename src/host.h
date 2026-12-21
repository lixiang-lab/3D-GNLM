#pragma once
#include "gnlm.h"
#include <vector>
#include <stdexcept>

namespace gnlm {
struct Device {
    uint8_t* in = nullptr;
    float* out = nullptr;
    Device(const std::vector<uint8_t>& padded, Config c) {
        validate(c);
        const size_t halo = c.search + c.patch - 2;
        if (padded.size() != (c.width + halo) * (c.height + halo) * (c.volume ? c.depth + halo : 1))
            throw std::invalid_argument("Incorrect padded input size");
        check(cudaMalloc(&in, padded.size()));
        try {
            check(cudaMalloc(&out, size_t(c.width) * c.height * c.depth * sizeof(float)));
            check(cudaMemcpy(in, padded.data(), padded.size(), cudaMemcpyHostToDevice));
        } catch (...) {
            cudaFree(in);
            cudaFree(out);
            throw;
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        cudaFree(out);
        cudaFree(in);
    }
};
} // namespace gnlm
