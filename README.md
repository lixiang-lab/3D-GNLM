### Non-local means on GPUs

The same [CUDA implementation](src/gnlm.cu) denoises individual images and volumes. The examples use a search width of 11, a patch width of 7 and a filtering strength of 10.

#### 3D GNLM

[3D GNLM: Efficient 3D Non-Local Means Kernel with Nested Reuse Strategies for Embedded GPUs](https://doi.org/10.1145/3744909)<br>
Xiang Li, Qiong Chang, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO), 22(3), Article 90, 2025*

Pass equally sized slices in volume order.

```sh
./build/gnlm 3d 11 7 10 out3d slice01.png slice02.png slice03.png
```

#### 2D NLM

[Efficient Parallel Implementation of Non-Local Means Algorithm on GPU](https://doi.org/10.1145/3725798.3725807)<br>
Xiang Li, Qiong Chang, Yun Li, Jun Miyazaki<br>
*17th Workshop on General Purpose Processing Using GPU (GPGPU), 55–61, 2025*

Pass one image to the 2D mode.

```sh
./build/gnlm 2d 11 7 10 out2d image.png
```

#### Build and test

Use CMake 3.24 or later, the CUDA Toolkit and a CUDA-capable NVIDIA GPU. Install OpenCV 4 with the core and imgcodecs modules.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```
