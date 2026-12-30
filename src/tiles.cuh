// Included in gnlm.cu after the scalar FP32 accumulator and shuffle helpers.
// All positions in a candidate patch contribute to a signed 32-bit SSD.
// An x warp produces 33-N adjacent outputs. Even tail lanes take part in shuffles.
template <int N> __device__ __forceinline__ int sum_x(int x) {
    int pair = x + __shfl_down_sync(mask, x, 1);
    if constexpr (N == 3)
        return pair + __shfl_down_sync(mask, x, 2);
    if constexpr (N == 5) {
        int four = pair + __shfl_down_sync(mask, pair, 2);
        return four + __shfl_down_sync(mask, x, 4);
    }
    if constexpr (N == 7) {
        int three = pair + __shfl_down_sync(mask, x, 2);
        int six = three + __shfl_down_sync(mask, three, 3);
        return six + __shfl_down_sync(mask, x, 6);
    }
    if constexpr (N == 9) {
        int four = pair + __shfl_down_sync(mask, pair, 2);
        int eight = four + __shfl_down_sync(mask, four, 4);
        return eight + __shfl_down_sync(mask, x, 8);
    }
    if constexpr (N == 11) {
        int three = pair + __shfl_down_sync(mask, x, 2);
        int five = three + __shfl_down_sync(mask, pair, 3);
        int ten = five + __shfl_down_sync(mask, five, 5);
        return ten + __shfl_down_sync(mask, x, 10);
    }
    return horizontal<M::Prefix>({x, 0}, N, 32);
}

template <int N>
__global__ void image_tile(const uint8_t* __restrict__ src, float* __restrict__ out, Config c, float scale) {
    constexpr int useful = 33 - N;
    const int lane = threadIdx.x, x = blockIdx.x * useful + lane;
    const int y = (blockIdx.y * warps + threadIdx.y) * rows;
    if (y >= c.height)
        return;
    const int pitch = c.width + c.search + N - 2;
    const int count = min(rows, c.height - y);
    const int last = count + N - 2;
    const auto* base = src + y * pitch + min(x, c.width + N - 2);
    const auto* ref = base + (c.search / 2) * (pitch + 1);
    Sum acc[rows] = {};
    for (int dy = 0; dy < c.search; dy++)
        for (int dx = 0; dx < c.search; dx++) {
            auto* other = base + dy * pitch + dx;
            int history[N], col = 0;
#pragma unroll
            for (int i = 0; i < N; i++) {
                history[i] = square(ref, other, i * pitch);
                col += history[i];
            }
#pragma unroll
            for (int j = 0; j < rows; j++) {
                if (j) {
                    int incoming = square(ref, other, min(j + N - 1, last) * pitch);
                    col += incoming - history[(j - 1) % N];
                    history[(j - 1) % N] = incoming;
                }
                int ssd = sum_x<N>(col);
                if (lane < useful && x < c.width && j < count)
                    acc[j].update(ssd, other[(j + N / 2) * pitch + N / 2], scale);
            }
        }
    if (lane < useful && x < c.width) {
#pragma unroll
        for (int j = 0; j < rows; j++)
            if (j < count)
                out[(y + j) * c.width + x] = acc[j].value / acc[j].weight;
    }
}

// Construct the eight overlapping z sums for one y row. The two schedules
// use either sliding differences (G0) or suffix and prefix sums (G4).
struct Patch {
    const uint8_t *a, *b;
    int pitch, plane, ymax, zmax;
    __device__ __forceinline__ int operator()(int y, int z) const {
        int i = min(y, ymax) * pitch + min(z, zmax) * plane;
        int d = int(a[i]) - int(b[i]);
        return d * d;
    }
};
template <int N, bool rolling> __device__ __forceinline__ void along_z(Patch p, int y, int (&v)[8]) {
    if constexpr (rolling) {
        int queue[N], sum = 0;
#pragma unroll
        for (int z = 0; z < N; z++) {
            queue[z] = p(y, z);
            sum += queue[z];
        }
        v[0] = sum;
#pragma unroll
        for (int k = 1; k < 8; k++) {
            int t = p(y, N + k - 1);
            sum += t - queue[(k - 1) % N];
            if constexpr (N < 7)
                queue[(k - 1) % N] = t;
            v[k] = sum;
        }
    } else {
        int common = 0;
#pragma unroll
        for (int z = 7; z < N; z++)
            common += p(y, z);
        v[7] = common;
#pragma unroll
        for (int k = 6; k >= 0; k--)
            v[k] = v[k + 1] + p(y, k);
        int entering = 0;
#pragma unroll
        for (int k = 1; k < 8; k++) {
            entering += p(y, N + k - 1);
            v[k] += entering;
        }
    }
}

template <int N, bool rolling, bool stage, bool merge>
__global__ void volume_tile(const uint8_t* __restrict__ src, float* __restrict__ out, Config c, float scale) {
    static_assert(rolling || N >= 7);
    constexpr int useful = 33 - N, H = N + 7, F = merge ? 15 : H;
    const int l = threadIdx.x, w = threadIdx.y;
    const int x0 = blockIdx.x * useful, y0 = blockIdx.y * 8, z0 = blockIdx.z * 8;
    const int x = x0 + l, z = z0 + 2 * w;
    const int m = c.search;
    int pitch = c.width + m + N - 2, height = c.height + m + N - 2, plane = pitch * height;
    auto* base = src + z0 * plane + y0 * pitch + x0;
    extern __shared__ uint8_t pixels[];
    if constexpr (stage) {
        // Stage only the union of the input regions for this block.
        int a = 32 + m - 1, b = H + m - 1;
        for (int i = w * 32 + l; i < a * b * b; i += 128) {
            int xx = min(i % a, pitch - 1 - x0), yy = min(i / a % b, height - 1 - y0);
            int zz = min(i / (a * b), c.depth + m + N - 3 - z0);
            pixels[i] = base[xx + yy * pitch + zz * plane];
        }
        __syncthreads();
        base = pixels;
        pitch = a;
        plane = a * b;
    }
    const int col = stage ? l : min(l, c.width + N - 2 - x0);
    const int ymax = stage ? H - 1 : min(H - 1, c.height + N - 2 - y0);
    const int zmax = stage ? H - 1 : min(H - 1, c.depth + N - 2 - z0);
    const int diag = 1 + pitch + plane;
    const auto* ref = base + (m / 2) * diag + col;
    const bool valid = l < useful && x < c.width;
    __shared__ int lines[8][F][32];
    Sum acc[8][2] = {};
    for (int dz = 0; dz < m; dz++)
        for (int dy = 0; dy < m; dy++) {
#pragma unroll 1
            for (int dx = 0; dx < m; dx++) {
                auto* other = base + dz * plane + dy * pitch + dx + col;
                Patch p{ref, other, pitch, plane, ymax, zmax};
                if constexpr (merge) {
                    // Rows [7,N) are common to all eight y outputs.
                    if (w == 0) {
                        int common[8] = {};
#pragma unroll 1
                        for (int i = 7; i < N; i++) {
                            int v[8];
                            along_z<N, false>(p, i, v);
#pragma unroll
                            for (int k = 0; k < 8; k++)
                                common[k] += v[k];
                        }
#pragma unroll
                        for (int k = 0; k < 8; k++)
                            lines[k][7][l] = common[k];
                    }
                    constexpr int extra = N < 11 ? 11 - N : 0, span = (14 - extra + 2) / 3;
                    const int begin = w == 0 ? 0 : extra + (w - 1) * span;
                    const int end = w == 0 ? extra : min(14, begin + span);
#pragma unroll 1
                    for (int i = begin; i < end; i++) {
                        int v[8];
                        along_z<N, false>(p, i < 7 ? i : i + N - 7, v);
#pragma unroll
                        for (int k = 0; k < 8; k++)
                            lines[k][i < 7 ? i : i + 1][l] = v[k];
                    }
                } else {
#pragma unroll 1
                    for (int i = w; i < H; i += 4) {
                        int v[8];
                        along_z<N, rolling>(p, i, v);
#pragma unroll
                        for (int k = 0; k < 8; k++)
                            lines[k][i][l] = v[k];
                    }
                }
                __syncthreads();
                int yz[8][2];
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const auto& band = lines[2 * w + k];
                    int sum = 0;
                    if constexpr (rolling) {
#pragma unroll
                        for (int i = 0; i < N; i++)
                            sum += band[i][l];
                        yz[0][k] = sum;
#pragma unroll
                        for (int i = 1; i < 8; i++) {
                            sum += band[N + i - 1][l] - band[i - 1][l];
                            yz[i][k] = sum;
                        }
                    } else {
#pragma unroll
                        for (int i = 7; i < F - 7; i++)
                            sum += band[i][l];
                        yz[7][k] = sum;
#pragma unroll
                        for (int i = 6; i >= 0; i--)
                            yz[i][k] = yz[i + 1][k] + band[i][l];
                        int entering = 0;
#pragma unroll
                        for (int i = 1; i < 8; i++) {
                            entering += band[F - 8 + i][l];
                            yz[i][k] += entering;
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int i = 0; i < 8; i++) {
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        int ssd = sum_x<N>(yz[i][k]);
                        if (valid && y0 + i < c.height && z + k < c.depth)
                            acc[i][k].update(ssd, other[(N / 2) * diag + i * pitch + (2 * w + k) * plane],
                                             scale);
                    }
                }
            }
        }
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            if (valid && y0 + i < c.height && z + k < c.depth)
                out[((z + k) * c.height + y0 + i) * c.width + x] = acc[i][k].value / acc[i][k].weight;
        }
    }
}

template <int N> void launch_image(const uint8_t* in, float* out, Config c, cudaStream_t stream) {
    const float scale = 1.0f / (N * N * c.h * c.h);
    image_tile<N><<<dim3(1 + (c.width - 1) / (33 - N), 1 + (c.height - 1) / (rows * warps)), dim3(32, warps),
                    0, stream>>>(in, out, c, scale);
}

template <int N> void launch_volume(const uint8_t* in, float* out, Config c, cudaStream_t stream) {
    auto kernel = volume_tile<N, true, false, false>;
    const int dyn = (31 + c.search) * (N + c.search + 6) * (N + c.search + 6);
    int scratch = 0;
    constexpr bool full = N == 7 || N == 9 || N == 11;
    bool staged = c.mode == M::G0R || c.mode == M::G4R || c.mode == M::G4C;
    bool rolling = c.mode == M::G0K || c.mode == M::G0R;
    bool compact = c.mode == M::G4C && N > 7;
    if constexpr (!full) {
        if (!rolling)
            throw std::invalid_argument("G4 kernels require patch 7, 9 or 11");
    } else if (!rolling)
        kernel = volume_tile<N, false, false, false>;
    if (staged) {
        const int staticBytes = 8 * (compact ? 15 : N + 7) * 32 * sizeof(int);
        const int required = staticBytes + dyn;
        int limit = 49152;
        if (required > limit) {
            int dev;
            check(cudaGetDevice(&dev));
            check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        }
        if (required <= limit) {
            kernel = volume_tile<N, true, true, false>;
            if constexpr (full) {
                if (!rolling)
                    kernel =
                        compact ? volume_tile<N, false, true, (N > 7)> : volume_tile<N, false, true, false>;
            }
            if (required > 49152)
                check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           limit - staticBytes));
            scratch = dyn;
        }
    }
    const float scale = 1.0f / (N * N * N * c.h * c.h);
    dim3 grid(1 + (c.width - 1) / (33 - N), 1 + (c.height - 1) / 8, 1 + (c.depth - 1) / 8);
    kernel<<<grid, dim3(32, 4), scratch, stream>>>(in, out, c, scale);
}

bool tile_shape(Config c) {
    const int halo = c.patch + c.search - 2;
    return size_t(c.width + halo) * (c.height + halo) * (c.volume ? c.depth + halo : 1) <= INT_MAX &&
           c.height <= (c.volume ? 8 : rows * warps) * 65535;
}

Mode choose(Config c) {
    if (!c.column_first || !tile_shape(c))
        return M::OS;
    if (!c.volume)
        return M::Image;
    // Empirical defaults for integrated GPUs, Blackwell and earlier
    // discrete GPUs. All schedules use the same accumulation order.
    int dev, major, integrated;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
    if (integrated) {
        if (c.search > 11)
            return c.patch == 11 ? M::G4K : M::G0K;
        if (c.patch == 11)
            return M::G4R;
        return c.patch <= 7 ? M::G0R : M::G0K;
    }
    if (major >= 12) {
        // Staging falls back to direct input if the input tile does not fit.
        if (c.search <= 11 && c.patch == 11)
            return M::G4C;
        if (c.search <= 11 && c.patch == 7)
            return M::G4R;
        return M::G0R;
    }
    if (c.search > 11)
        return M::G0K;
    if (c.patch == 9 || c.patch == 11) {
        if (size_t(c.width) * c.height * c.depth >= 524288)
            return M::G4K;
        return c.patch == 11 ? M::G4C : M::G4R;
    }
    return c.patch >= 15 ? M::G0R : M::G0K;
}

void run_tile(const uint8_t* in, float* out, Config c, cudaStream_t stream) {
    if (!tile_shape(c) || !c.column_first)
        throw std::invalid_argument("tile requires column order and 32-bit indexing");
    if (c.mode == M::Image) {
        if (c.volume)
            throw std::invalid_argument("image mode requires 2D input");
        switch (c.patch) {
        case 3:
            return launch_image<3>(in, out, c, stream);
        case 5:
            return launch_image<5>(in, out, c, stream);
        case 7:
            return launch_image<7>(in, out, c, stream);
        case 9:
            return launch_image<9>(in, out, c, stream);
        case 11:
            return launch_image<11>(in, out, c, stream);
        case 13:
            return launch_image<13>(in, out, c, stream);
        case 15:
            return launch_image<15>(in, out, c, stream);
        case 17:
            return launch_image<17>(in, out, c, stream);
        }
    }
    if (!c.volume)
        throw std::invalid_argument("volume mode requires 3D input");
    switch (c.patch) {
    case 3:
        return launch_volume<3>(in, out, c, stream);
    case 5:
        return launch_volume<5>(in, out, c, stream);
    case 7:
        return launch_volume<7>(in, out, c, stream);
    case 9:
        return launch_volume<9>(in, out, c, stream);
    case 11:
        return launch_volume<11>(in, out, c, stream);
    case 13:
        return launch_volume<13>(in, out, c, stream);
    case 15:
        return launch_volume<15>(in, out, c, stream);
    case 17:
        return launch_volume<17>(in, out, c, stream);
    default:
        throw std::invalid_argument("invalid volume patch");
    }
}
