# GPU Non-Local Means

A CUDA implementation of non-local means denoising for 2D images and 3D volumes.

## Publication

[3D GNLM: Efficient 3D Non-Local Means Kernel with Nested Reuse Strategies for Embedded GPUs](https://doi.org/10.1145/3744909)<br>
Xiang Li, Qiong Chang, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO)*, 22(3), Article 90, 2025.

[Efficient Parallel Implementation of Non-Local Means Algorithm on GPU](https://doi.org/10.1145/3725798.3725807)<br>
Xiang Li, Qiong Chang, Yun Li, Jun Miyazaki<br>
*17th Workshop on General Purpose Processing Using GPU (GPGPU)*, 55–61, 2025.

## Requirements

- NVIDIA GPU and CUDA Toolkit
- C++17 compiler and CMake 3.22 or later
- OpenCV 4 with `core` and `imgcodecs` for the CLI. Use `-DGNLM_CLI=OFF` to build without OpenCV.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Usage

The three numbers specify the search width (odd, 1–129), patch width (odd, 3–17) and filtering strength. The default `--mode auto` selects a kernel for the GPU and input. Use `--mode os` for the original kernel.

Single image

```sh
./build/gnlm 2d 11 7 10 out2d data/512.bmp
```

Batch of independent images

```sh
for file in images/*.png; do
    ./build/gnlm 2d 11 7 10 "results/$(basename "$file" .png)" "$file"
done
```

One 3D volume with equal-sized slices in depth order

```sh
./build/gnlm 3d 11 7 10 out3d slice01.png slice02.png slice03.png
```

The program writes one grayscale BMP per slice and an `output.bin` file. The binary file starts with three native `int` values (depth, height, width), followed by `uint8` pixels in slice order.

## CUDA API

Link against `gnlm_core`. Pad each side of each spatial axis by `(search + patch - 2) / 2` using `BORDER_REFLECT_101`. For 2D, set `config.volume = false`, use depth 1 and pad only x and y. Both buffers are contiguous on the GPU. The output contains one float per voxel.

```cpp
#include "gnlm.h"

cudaError_t denoise(const std::uint8_t* padded, float* output,
                    int width, int height, int depth) {
    gnlm::Config config{width, height, depth};
    gnlm::launch(padded, output, config);
    return cudaStreamSynchronize(nullptr);
}
```

## Benchmark

Profile the 2D and 3D kernels with NVIDIA Nsight Systems.

```sh
nsys profile --trace=cuda --sample=none --stats=true ./build/gnlm 2d 11 7 10 out2d data/512.bmp
nsys profile --trace=cuda --sample=none --stats=true ./build/gnlm 3d 11 7 10 out3d slice01.png slice02.png slice03.png
```

## Citation

```bibtex
@article{li2025gnlm,
  author    = {Li, Xiang and Chang, Qiong and Li, Yun and Miyazaki, Jun},
  title     = {{3D GNLM}: Efficient {3D} Non-Local Means Kernel with Nested Reuse Strategies for Embedded {GPUs}},
  journal   = {ACM Transactions on Architecture and Code Optimization},
  year      = {2025},
  volume    = {22},
  number    = {3},
  articleno = {90},
  numpages  = {22},
  doi       = {10.1145/3744909}
}

@inproceedings{li2025nlm,
  author    = {Li, Xiang and Chang, Qiong and Li, Yun and Miyazaki, Jun},
  title     = {Efficient Parallel Implementation of Non-Local Means Algorithm on {GPU}},
  booktitle = {Proceedings of the 17th Workshop on General Purpose Processing Using {GPU}},
  year      = {2025},
  pages     = {55--61},
  doi       = {10.1145/3725798.3725807}
}
```
