#include "host.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
using namespace gnlm;

int reflect(int i, int n) {
    if (n == 1)
        return 0;
    while (i < 0 || i >= n)
        i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

void test(Config c, int pattern) {
    int w = c.width, h = c.height, d = c.depth, n = c.patch, m = c.search;
    int pad = (n + m - 2) / 2, pitch = w + 2 * pad, plane = pitch * (h + 2 * pad), pZ = c.volume ? pad : 0;
    std::vector<uint8_t> v(plane * (d + 2 * pZ));
    std::mt19937 rng(20261221);
    std::vector<uint8_t> raw(w * h * d);
    for (auto& x : raw)
        x = pattern == 2 ? (rng() & 1) * 255 : rng() % 32;
    for (int z = -pZ; z < d + pZ; ++z)
        for (int y = -pad; y < h + pad; ++y)
            for (int x = -pad; x < w + pad; ++x)
                v[(z + pZ) * plane + (y + pad) * pitch + x + pad] =
                    raw[(pattern == 1 ? 0 : reflect(z, d)) * w * h + reflect(y, h) * w + reflect(x, w)];
    std::vector<double> gold(raw.size());
    const int mid = pad * (1 + pitch + (c.volume ? plane : 0));
    const int nz = c.volume ? n : 1, mz = c.volume ? m : 1;
#pragma omp parallel for
    for (int i = 0; i < w * h * d; ++i) {
        int a = mid + i % w + i / w % h * pitch + i / (w * h) * plane;
        double num = 0, den = 0;
        for (int dz = -mz / 2; dz <= mz / 2; ++dz)
            for (int dy = -m / 2; dy <= m / 2; ++dy)
                for (int dx = -m / 2; dx <= m / 2; ++dx) {
                    int off = dz * plane + dy * pitch + dx;
                    int64_t ssd = 0;
                    for (int k = -nz / 2; k <= nz / 2; ++k)
                        for (int j = -n / 2; j <= n / 2; ++j)
                            for (int t = -n / 2; t <= n / 2; ++t) {
                                int p = a + k * plane + j * pitch + t;
                                int diff = int(v[p]) - int(v[p + off]);
                                ssd += diff * diff;
                            }
                    double weight = std::exp(-double(ssd) / (double(n) * n * nz * c.h * c.h));
                    num += v[a + off] * weight;
                    den += weight;
                }
        gold[i] = num / den;
    }
    Device gpu(v, c);
    std::vector<float> actual(raw.size()), first;
    double worst = 0;
    for (int mode = 0; mode < 7; mode++)
        for (bool col : {false, true}) {
            c.mode = Mode(mode);
            c.column_first = col;
            check(cudaMemset(gpu.out, 0xff, actual.size() * sizeof(float)));
            launch(gpu.in, gpu.out, c);
            check(cudaMemcpy(actual.data(), gpu.out, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (first.empty())
                first = actual;
            for (size_t i = 0; i < gold.size(); ++i) {
                double error = std::abs(gold[i] - actual[i]);
                if (!std::isfinite(error) || error > 1e-4 || first[i] != actual[i]) {
                    std::fprintf(stderr, "FAIL %s col=%d N=%d voxel=%zu gpu=%g cpu=%g first=%g error=%g\n",
                                 names[mode], col, n, i, actual[i], gold[i], first[i], error);
                    std::exit(1);
                }
                worst = std::max(worst, error);
            }
        }
    std::printf("%d,%d,%d,%d,%d,%d,%g,%d,14,%.10g\n", c.volume ? 3 : 2, w, h, d, m, n, c.h, pattern, worst);
}

int main() {
    std::puts("dim,width,height,depth,M,N,h,pattern,variants,max_error");
    for (int n = 3; n <= 17; n += 2) {
        test({35, 11, 3, 3, n}, 0);
        test({33, 9, 2, 3, n}, 1);
        test({37, 13, 1, 3, n, 10, Mode::OS, true, false}, 0);
    }
    test({1, 1, 1, 1, 3}, 0);
    test({32, 8, 4, 3, 17, 95}, 2);
    test({6, 10, 3, 11, 7}, 0);
    test({65, 17, 1, 11, 11, 10, Mode::OS, true, false}, 0);
    test({17, 39, 5, 5, 5}, 0);
}
