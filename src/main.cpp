#include "host.h"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <algorithm>
#include <charconv>
#include <string_view>
using namespace gnlm;

template <class T> T number(std::string_view s) {
    T value{};
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("Invalid numeric parameter");
    return value;
}

int main(int argc, char** argv) try {
    if (argc < 7 || (std::string(argv[1]) != "2d" && std::string(argv[1]) != "3d"))
        throw std::invalid_argument("Usage: gnlm 2d|3d SEARCH PATCH H OUT_DIR [--mode NAME] [--order "
                                    "column|horizontal] IMAGE [SLICE ...]");
    Config c{};
    c.volume = std::string(argv[1]) == "3d";
    c.search = number<int>(argv[2]);
    c.patch = number<int>(argv[3]);
    c.h = number<float>(argv[4]);
    int first = 6;
    while (first < argc && std::string_view(argv[first]).substr(0, 2) == "--") {
        std::string_view key = argv[first++];
        if (first == argc)
            throw std::invalid_argument("Missing option value");
        std::string_view value = argv[first++];
        if (key == "--mode") {
            auto it = std::find(std::begin(names), std::end(names), value);
            if (it == std::end(names))
                throw std::invalid_argument("Unknown mode");
            c.mode = Mode(it - std::begin(names));
        } else if (key == "--order" && (value == "column" || value == "horizontal")) {
            c.column_first = value == "column";
        } else
            throw std::invalid_argument("Invalid option or order");
    }
    c.depth = argc - first;
    if (!c.depth)
        throw std::invalid_argument("Missing image");
    auto read = [](const char* path) {
        auto img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (img.empty())
            throw std::runtime_error(std::string("Cannot read ") + path);
        return img;
    };
    auto image = read(argv[first]);
    c.width = image.cols;
    c.height = image.rows;
    validate(c);
    const int pad = (c.search + c.patch - 2) / 2, pz = c.volume ? pad : 0;
    const int w = c.width + 2 * pad, h = c.height + 2 * pad;
    const size_t plane = size_t(w) * h, pixels = size_t(c.width) * c.height;
    std::vector<uint8_t> input(plane * (c.depth + 2 * pz));
    for (int z = 0; z < c.depth; ++z) {
        if (z)
            image = read(argv[first + z]);
        if (image.cols != c.width || image.rows != c.height)
            throw std::invalid_argument("Slice size mismatch");
        cv::Mat target(h, w, CV_8U, input.data() + (pz + z) * plane);
        cv::copyMakeBorder(image, target, pad, pad, pad, pad, cv::BORDER_REFLECT_101);
    }
    for (int z = -pz; z < c.depth + pz; ++z)
        if (z < 0 || z >= c.depth) {
            int from = cv::borderInterpolate(z, c.depth, cv::BORDER_REFLECT_101);
            std::copy_n(input.data() + (pz + from) * plane, plane, input.data() + (pz + z) * plane);
        }
    Device gpu(input, c);
    launch(gpu.in, gpu.out, c);
    std::vector<float> output(pixels * c.depth);
    check(cudaMemcpy(output.data(), gpu.out, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::filesystem::path dir = argv[5];
    std::filesystem::create_directories(dir);
    std::ofstream file(dir / "output.bin", std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    int shape[] = {c.depth, c.height, c.width};
    file.write(reinterpret_cast<char*>(shape), sizeof(shape));
    std::vector<uint8_t> bytes(pixels);
    for (int z = 0; z < c.depth; ++z) {
        for (size_t i = 0; i < pixels; ++i)
            bytes[i] = uint8_t(std::clamp(output[z * pixels + i], 0.f, 255.f));
        file.write(reinterpret_cast<char*>(bytes.data()), pixels);
        auto path = dir / (c.volume ? "i_" + std::to_string(z) + "_result.bmp" : "output.bmp");
        if (!cv::imwrite(path.string(), cv::Mat(c.height, c.width, CV_8U, bytes.data())))
            throw std::runtime_error("Cannot save output");
    }
    file.close();
} catch (const std::exception& e) {
    std::cerr << "gnlm: " << e.what() << '\n';
    return 1;
}
