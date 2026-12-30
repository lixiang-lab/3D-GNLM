#include "gnlm.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace gnlm {
namespace {
constexpr int rows = 8, warps = 4;
constexpr unsigned mask = 0xffffffffu;
using M = Mode;

__device__ int scan(int v) {
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int t = __shfl_up_sync(mask, v, d);
        if (threadIdx.x >= d)
            v += t;
    }
    return v;
}

template <M mode> __device__ int horizontal(int2 v, int length, int gap) {
    const int lane = threadIdx.x;
    if constexpr (mode == M::Prefix || mode == M::Prefix32) {
        const int p = scan(v.x);
        int left = __shfl_up_sync(mask, p, 1);
        int right = __shfl_down_sync(mask, p, length - 1);
        if constexpr (mode == M::Prefix32) {
            int other = scan(v.y);
            int tail = __shfl_sync(mask, other, (lane + length - 1) & 31);
            int carry = __shfl_sync(mask, p, 31);
            if (lane + length > 32)
                right = carry + tail;
        }
        return right - (lane ? left : 0);
    } else if constexpr (mode == M::Group) {
        const int pos = lane & (gap - 1);
        int sum = v.x;
        for (int i = 1; i < length && i < gap; ++i)
            sum += __shfl_sync(mask, pos < i ? v.y : v.x, (pos + i) & (gap - 1), gap);
        return sum + (length > gap ? v.y : 0);
    } else {
        int sum = v.x;
        for (int i = 1; i < length; ++i)
            sum += __shfl_down_sync(mask, v.x, i);
        return sum;
    }
}

__device__ int square(const uint8_t* a, const uint8_t* b, size_t p) {
    int d = int(a[p]) - int(b[p]);
    return d * d;
}

template <bool first> __device__ int term(const uint8_t* a, const uint8_t* b, size_t p, size_t dy) {
    if constexpr (first)
        return square(a, b, p);
    return square(a, b, p + dy) - square(a, b, p);
}

__device__ void add(int2& a, int2 b) {
    a.x += b.x;
    a.y += b.y;
}

template <M mode, bool column, bool volume, bool first>
__device__ int2 distance(const uint8_t* a, const uint8_t* b, int x, int width, size_t pitch, size_t plane,
                         int n, bool paired) {
    constexpr bool two = mode == M::Group || mode == M::Prefix32;
    constexpr int chunk = mode == M::RS1 ? 2 : mode == M::RS2 ? 3 : mode == M::RS3 ? 4 : 32;
    int gap = mode == M::Group ? (n <= 3 ? 2 : n <= 5 ? 4 : n <= 9 ? 8 : 16) : 32;
    int2 result{};
    for (int j = 0; j < n; j += chunk) {
        const int len = min(chunk, n - j);
        const int lo = min(x + j, width + n - 2), hi = min(x + j + gap, width + n - 2);
        int2 front{}, shared{}, back{};
        for (int k = 0; k < (volume ? n + int(paired) : 1); ++k) {
            int2 slice{};
            for (int t = 0; t < (first ? n : 1); ++t) {
                const size_t p = k * plane + t * pitch;
                int2 v{term<first>(a, b, p + lo, n * pitch), 0};
                if constexpr (two)
                    v.y = term<first>(a, b, p + hi, n * pitch);
                if constexpr (!column)
                    v = {horizontal<mode>(v, len, gap), 0};
                add(slice, v);
            }
            if (k == 0)
                front = slice;
            else if (k == n)
                back = slice;
            else
                add(shared, slice);
        }
        add(front, shared);
        if constexpr (volume)
            add(back, shared);
        if constexpr (column) {
            result.x += horizontal<mode>(front, len, gap);
            if (volume && paired)
                result.y += horizontal<mode>(back, len, gap);
        } else {
            result.x += front.x;
            if constexpr (volume)
                result.y += back.x;
        }
    }
    return result;
}

struct Sum {
    float value, weight;
    __device__ void update(int ssd, int center, float scale) {
        float w = expf(-ssd * scale);
        value += center * w;
        weight += w;
    }
};

#include "tiles.cuh"

template <M mode, bool column, bool volume>
__global__ void filter(const uint8_t* input, float* out, Config c, int useful, float scale) {
    int lane = threadIdx.x, x0 = blockIdx.x * useful, x = x0 + lane;
    const int n = c.patch, m = c.search, z = volume ? 2 * blockIdx.z : 0;
    const bool paired = volume && z + 1 < c.depth;
    const int pad = (n + m - 2) / 2;
    const size_t pitch = c.width + 2 * pad, plane = pitch * (c.height + 2 * pad);
    const size_t outplane = size_t(c.width) * c.height;
    const size_t diagonal = 1 + pitch + (volume ? plane : 0);
    const bool emit = lane < useful && x < c.width;
    for (unsigned y0 = (blockIdx.y * warps + threadIdx.y) * rows; y0 < unsigned(c.height);
         y0 += gridDim.y * warps * rows) {
        Sum sums[rows][volume ? 2 : 1]{};
        auto base = input + z * plane + y0 * pitch;
        auto a = base + (m / 2) * diagonal;
        for (int dz = 0; dz < (volume ? m : 1); ++dz)
            for (int dy = 0; dy < m; ++dy)
                for (int dx = 0; dx < m; ++dx) {
                    auto b = base + dz * plane + dy * pitch + dx;
                    auto center = b + (n / 2) * diagonal + min(x, c.width - 1);
                    int2 ssd =
                        distance<mode, column, volume, true>(a, b, x, c.width, pitch, plane, n, paired);
#pragma unroll
                    for (int y = 0; y < rows; ++y) {
                        if (y0 + y >= unsigned(c.height))
                            break;
                        if (y) {
                            size_t off = (y - 1) * pitch;
                            add(ssd, distance<mode, column, volume, false>(a + off, b + off, x, c.width,
                                                                           pitch, plane, n, paired));
                        }
                        if (emit) {
                            sums[y][0].update(ssd.x, center[y * pitch], scale);
                            if (paired)
                                sums[y][1].update(ssd.y, center[y * pitch + plane], scale);
                        }
                    }
                }
#pragma unroll
        for (int y = 0; y < rows; ++y)
            if (emit && y0 + y < unsigned(c.height)) {
                size_t p = z * outplane + size_t(y0 + y) * c.width + x;
                out[p] = sums[y][0].value / sums[y][0].weight;
                if (paired)
                    out[p + outplane] = sums[y][1].value / sums[y][1].weight;
            }
    }
}

template <M mode> void run(const uint8_t* in, float* out, Config c, cudaStream_t stream) {
    const int n = c.patch;
    const int useful = mode == M::OS || mode == M::Prefix ? 33 - n
                       : mode == M::RS1                   ? 31
                       : mode == M::RS2                   ? 30
                       : mode == M::RS3                   ? 29
                                                          : 32;
    dim3 block(32, warps), grid(1 + (c.width - 1) / useful,
                                std::min(65535, 1 + (c.height - 1) / (rows * warps)), (c.depth + 1) / 2);
    float scale = 1.0f / (n * n * (c.volume ? n : 1) * c.h * c.h);
    auto kernel = c.volume ? (c.column_first ? filter<mode, true, true> : filter<mode, false, true>)
                           : (c.column_first ? filter<mode, true, false> : filter<mode, false, false>);
    kernel<<<grid, block, 0, stream>>>(in, out, c, useful, scale);
}
} // namespace

void check(cudaError_t s) {
    if (s != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(s));
}

void validate(Config c) {
    if (c.width < 1 || c.height < 1 || c.depth < 1 || c.depth > 131070 || (!c.volume && c.depth != 1))
        throw std::invalid_argument("Invalid dimensions or 2D input count");
    if (c.patch < 3 || c.patch > 17 || !(c.patch & 1) || c.search < 1 || !(c.search & 1) || c.search > 129)
        throw std::invalid_argument("Odd patch 3..17 and odd search 1..129 required");
    if (!std::isfinite(c.h) || c.h < 1e-12f || c.h > 1e12f)
        throw std::invalid_argument("Invalid h");
    if (c.width > INT_MAX - 256 || c.height > INT_MAX - 256 ||
        size_t(c.width + 256) * (c.height + 256) > SIZE_MAX / (c.depth + 256) / 4)
        throw std::overflow_error("Image too large");
}

void launch(const uint8_t* in, float* out, Config c, cudaStream_t stream) {
    validate(c);
    if (!in || !out)
        throw std::invalid_argument("Null device buffers");
    if (c.mode == Mode::Auto)
        c.mode = choose(c);
    if (c.mode >= Mode::Image && c.mode <= Mode::G4C) {
        run_tile(in, out, c, stream);
        check(cudaGetLastError());
        return;
    }
    using Fn = decltype(&run<M::OS>);
    static constexpr Fn dispatch[] = {run<M::OS>,     run<M::RS1>,      run<M::RS2>,  run<M::RS3>,
                                      run<M::Prefix>, run<M::Prefix32>, run<M::Group>};
    if (unsigned(c.mode) >= sizeof(dispatch) / sizeof(Fn))
        throw std::invalid_argument("Invalid mode");
    dispatch[int(c.mode)](in, out, c, stream);
    check(cudaGetLastError());
}
} // namespace gnlm
