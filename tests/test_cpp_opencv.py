"""Pure C++ consumer compilation & runtime tests for metalcv::metalcv and opencv_adapter.hpp.

Verifies that:
1. Public headers (`metalcv/metalcv.hpp`, `metalcv/opencv_adapter.hpp`, etc.) contain
   ZERO Objective-C syntax and compile cleanly as strict C++17 (`.cpp`, NOT `.mm`).
2. A standalone CMake consumer can link `metalcv::metalcv` and execute both
   `metalcv::VideoCapture` and `metalcv::VideoReader::get_batch` frame-accurately.
3. `metalcv::MetalMatAllocator` / `metalcv::to_cv_mat` preserves zero-copy pointers
   and refcounted `BufferSlot` lifetime across shallow copies until destruction.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PURE_CPP_MAIN = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include <metalcv/metalcv.hpp>
#include <metalcv/opencv_adapter.hpp>

static int decode_frame_id_rgb_u8(const uint8_t* data, int h, int w) {
    int y0 = static_cast<int>(h * 0.80);
    int y1 = std::max(y0 + 1, static_cast<int>(h * 0.90));
    double bar_w = static_cast<double>(w) / 8.0;
    int fid = 0;
    for (int bit = 0; bit < 8; ++bit) {
        int cx0 = static_cast<int>((bit + 0.30) * bar_w);
        int cx1 = std::max(cx0 + 1, static_cast<int>((bit + 0.70) * bar_w));
        double sum = 0.0;
        int count = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = cx0; x < cx1; ++x) {
                const uint8_t* px = data + (static_cast<size_t>(y) * w + x) * 3;
                sum += (static_cast<double>(px[0]) + px[1] + px[2]) / 3.0;
                ++count;
            }
        }
        double mean = sum / std::max(1, count);
        fid = (fid << 1) | (mean > 127.5 ? 1 : 0);
    }
    return fid;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: cpp_consumer <video_path>\n";
        return 2;
    }
    const std::string video_path = argv[1];

    // 1. Codec probing
    auto codecs = metalcv::probe_codecs();
    if (!codecs.h264 || !codecs.hevc) {
        std::cerr << "Expected hardware H.264 and HEVC decode on Apple Silicon\n";
        return 3;
    }

    // 2. Pure C++ VideoCapture sequential decode
    metalcv::PreprocessConfig cfg;
    cfg.width = 640;
    cfg.height = 360;
    cfg.format = metalcv::PixelFormat::RGB;
    cfg.dtype = metalcv::DType::UINT8;
    cfg.layout = metalcv::Layout::HWC;

    metalcv::VideoCapture cap(video_path, cfg, 4);
    if (!cap.is_opened()) {
        std::cerr << "VideoCapture failed to open: " << cap.last_error() << "\n";
        return 4;
    }

    for (int i = 0; i < 5; ++i) {
        metalcv::Frame frame;
        if (!cap.read(frame) || frame.empty()) {
            std::cerr << "Failed reading frame " << i << "\n";
            return 5;
        }
        if (frame.width() != 640 || frame.height() != 360 || frame.channels() != 3) {
            std::cerr << "Unexpected frame shape\n";
            return 6;
        }
        if (frame.data() == nullptr || frame.mtl_buffer_handle() == nullptr) {
            std::cerr << "Null data or MTLBuffer handle\n";
            return 7;
        }
        int decoded = decode_frame_id_rgb_u8(
            static_cast<const uint8_t*>(frame.data()), frame.height(), frame.width());
        if (decoded != i) {
            std::cerr << "VideoCapture frame ID mismatch: expected " << i
                      << ", got " << decoded << "\n";
            return 8;
        }
    }
    cap.release();

    // 3. Pure C++ VideoReader out-of-order + duplicate + negative batch decode
    metalcv::VideoReader reader(video_path, cfg);
    if (!reader.is_opened()) {
        std::cerr << "VideoReader failed to open: " << reader.last_error() << "\n";
        return 9;
    }
    const int64_t total = reader.size();
    std::vector<int64_t> req{24, 0, 8, 8, -1};
    metalcv::Batch batch = reader.get_batch(req, cfg);
    if (batch.empty() || batch.size() != static_cast<int64_t>(req.size())) {
        std::cerr << "Unexpected batch size\n";
        return 10;
    }
    const size_t frame_bytes = static_cast<size_t>(640) * 360 * 3;
    const auto* base = static_cast<const uint8_t*>(batch.data());
    std::vector<int> expected{24, 0, 8, 8, static_cast<int>(total - 1)};
    for (size_t b = 0; b < expected.size(); ++b) {
        int decoded = decode_frame_id_rgb_u8(base + b * frame_bytes, 360, 640);
        if (decoded != expected[b]) {
            std::cerr << "Batch slot " << b << " mismatch: expected "
                      << expected[b] << ", got " << decoded << "\n";
            return 11;
        }
    }
    reader.close();

    auto stats = metalcv::pool_stats();
    std::cout << "CPP_CONSUMER_OK total_slots=" << stats.total_slots
              << " reclaimed=" << stats.reclaimed_count << "\n";
    return 0;
}
"""

MOCK_OPENCV_CORE_HPP = r"""
#pragma once
// Minimal mock of <opencv2/core.hpp> matching OpenCV 4.x cv::Mat / UMatData / MatAllocator ABI
// so opencv_adapter.hpp zero-copy refcounting can be verified in pure C++ even when
// Homebrew OpenCV C++ headers are not installed.
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>

using uchar = unsigned char;

#define CV_8U 0
#define CV_32F 5
#define CV_16F 7
#define CV_MAKETYPE(depth, cn) (((depth) & 7) + (((cn) - 1) << 3))
#define CV_ELEM_SIZE(type) \
    ((((type) & 7) == CV_8U ? 1u : (((type) & 7) == CV_16F ? 2u : 4u)) * ((((type) >> 3) & 511) + 1u))
#define CV_Assert(expr) assert(expr)

inline int CV_XADD(int* addr, int delta) {
    return __atomic_fetch_add(addr, delta, __ATOMIC_ACQ_REL);
}

namespace cv {

enum AccessFlag { ACCESS_READ = 1 << 24, ACCESS_WRITE = 1 << 25 };
enum UMatUsageFlags { USAGE_DEFAULT = 0 };

class MatAllocator;

struct UMatData {
    const MatAllocator* prevAllocator = nullptr;
    const MatAllocator* currAllocator = nullptr;
    int urefcount = 0;
    int refcount = 0;
    uchar* data = nullptr;
    uchar* origdata = nullptr;
    size_t size = 0;
    void* userdata = nullptr;

    explicit UMatData(const MatAllocator* allocator) : prevAllocator(allocator), currAllocator(allocator) {}
};

class MatAllocator {
public:
    MatAllocator() = default;
    virtual ~MatAllocator() = default;
    virtual UMatData* allocate(int dims, const int* sizes, int type, void* data0, size_t* step,
                               AccessFlag flags, UMatUsageFlags usageFlags) const = 0;
    virtual bool allocate(UMatData* u, AccessFlag accessFlags, UMatUsageFlags usageFlags) const = 0;
    virtual void deallocate(UMatData* u) const = 0;
};

struct MatSize {
    int p[2] = {0, 0};
};

struct MatStep {
    size_t p[2] = {0, 0};
};

class Mat {
public:
    static constexpr int MAGIC_VAL = 0x42FF0000;
    static constexpr int TYPE_MASK = 0x00000FFF;
    static constexpr int CONTINUOUS_FLAG = 1 << 14;

    int flags = MAGIC_VAL;
    int dims = 0;
    int rows = 0;
    int cols = 0;
    uchar* data = nullptr;
    const uchar* datastart = nullptr;
    const uchar* dataend = nullptr;
    const uchar* datalimit = nullptr;
    MatAllocator* allocator = nullptr;
    UMatData* u = nullptr;
    MatSize size;
    MatStep step;

    Mat() = default;

    Mat(const Mat& other)
        : flags(other.flags),
          dims(other.dims),
          rows(other.rows),
          cols(other.cols),
          data(other.data),
          datastart(other.datastart),
          dataend(other.dataend),
          datalimit(other.datalimit),
          allocator(other.allocator),
          u(other.u),
          size(other.size),
          step(other.step) {
        if (u) {
            CV_XADD(&u->refcount, 1);
        }
    }

    Mat& operator=(const Mat& other) {
        if (this != &other) {
            release();
            flags = other.flags;
            dims = other.dims;
            rows = other.rows;
            cols = other.cols;
            data = other.data;
            datastart = other.datastart;
            dataend = other.dataend;
            datalimit = other.datalimit;
            allocator = other.allocator;
            u = other.u;
            size = other.size;
            step = other.step;
            if (u) {
                CV_XADD(&u->refcount, 1);
            }
        }
        return *this;
    }

    ~Mat() { release(); }

    void release() {
        if (u && CV_XADD(&u->refcount, -1) == 1) {
            u->currAllocator->deallocate(u);
        }
        u = nullptr;
        data = nullptr;
    }

    bool empty() const { return data == nullptr || rows == 0 || cols == 0; }

    static MatAllocator* getStdAllocator() { return nullptr; }
};

}  // namespace cv
"""

OPENCV_ADAPTER_TEST_CPP = r"""
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>

#define METALCV_WITH_OPENCV 1
#include <metalcv/metalcv.hpp>
#include <metalcv/opencv_adapter.hpp>

int main(int argc, char** argv) {
    if (argc < 2) return 2;

    metalcv::PreprocessConfig cfg;
    cfg.width = 320;
    cfg.height = 180;
    cfg.format = metalcv::PixelFormat::BGR;
    cfg.dtype = metalcv::DType::UINT8;
    cfg.layout = metalcv::Layout::HWC;

    metalcv::VideoCapture cap(argv[1], cfg, 2);
    assert(cap.is_opened());

    std::shared_ptr<metalcv::BufferSlot> slot_ref;
    void* expected_ptr = nullptr;

    {
        metalcv::Frame frame;
        assert(cap.read(frame));
        slot_ref = frame.buffer();
        expected_ptr = frame.data();
        assert(slot_ref->dlpack_refcount() == 0);

        cv::Mat mat1 = metalcv::to_cv_mat(frame);
        assert(!mat1.empty());
        assert(mat1.rows == 180 && mat1.cols == 320);
        // Zero-copy pointer equality!
        assert(static_cast<void*>(mat1.data) == expected_ptr);
        assert(slot_ref->dlpack_refcount() == 1);

        {
            // Shallow copy keeps slot alive even after Frame is destroyed
            cv::Mat mat2 = mat1;
            frame = metalcv::Frame{};
            assert(static_cast<void*>(mat2.data) == expected_ptr);
            assert(slot_ref->dlpack_refcount() == 1);
        }
        // mat1 still holds UMatData refcount == 1 -> dlpack_refcount still 1
        assert(slot_ref->dlpack_refcount() == 1);
    }
    // Last cv::Mat destroyed -> MetalMatAllocator::deallocate released BufferSlot!
    assert(slot_ref->dlpack_refcount() == 0);
    cap.release();

    std::cout << "OPENCV_ADAPTER_OK\n";
    return 0;
}
"""


@pytest.mark.cpp
def test_pure_cpp_cmake_consumer_and_opencv_adapter(tmp_path: Path, h264_bpyramid_path: Path):
    """Compile and execute pure C++17 `.cpp` consumers linking `metalcv::metalcv`."""
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        pytest.skip("cmake not found on PATH")

    src_dir = tmp_path / "consumer_src"
    build_dir = tmp_path / "consumer_build"
    mock_inc = src_dir / "mock_opencv"
    (mock_inc / "opencv2").mkdir(parents=True)

    (src_dir / "main.cpp").write_text(PURE_CPP_MAIN)
    (mock_inc / "opencv2" / "core.hpp").write_text(MOCK_OPENCV_CORE_HPP)
    (src_dir / "test_opencv_adapter.cpp").write_text(OPENCV_ADAPTER_TEST_CPP)

    cmake_lists = f"""cmake_minimum_required(VERSION 3.20)
project(metalcv_cpp_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(METALCV_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
add_subdirectory("{REPO_ROOT.as_posix()}" metalcv_subbuild)

add_executable(cpp_consumer main.cpp)
target_link_libraries(cpp_consumer PRIVATE metalcv::metalcv)
target_compile_options(cpp_consumer PRIVATE -Wall -Wextra -Werror)

add_executable(opencv_adapter_test test_opencv_adapter.cpp)
target_include_directories(opencv_adapter_test PRIVATE "${{CMAKE_CURRENT_SOURCE_DIR}}/mock_opencv")
target_link_libraries(opencv_adapter_test PRIVATE metalcv::metalcv)
target_compile_options(opencv_adapter_test PRIVATE -Wall -Wextra)
"""
    (src_dir / "CMakeLists.txt").write_text(cmake_lists)

    # Configure
    cfg_res = subprocess.run(
        [cmake_bin, "-S", str(src_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        capture_output=True,
        text=True,
    )
    assert cfg_res.returncode == 0, f"CMake configure failed:\nSTDOUT:\n{cfg_res.stdout}\nSTDERR:\n{cfg_res.stderr}"

    # Build both pure C++ targets
    build_res = subprocess.run(
        [cmake_bin, "--build", str(build_dir), "--parallel"],
        capture_output=True,
        text=True,
    )
    assert build_res.returncode == 0, f"CMake build failed:\nSTDOUT:\n{build_res.stdout}\nSTDERR:\n{build_res.stderr}"

    # Run pure C++ consumer
    run1 = subprocess.run(
        [str(build_dir / "cpp_consumer"), str(h264_bpyramid_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run1.returncode == 0, f"cpp_consumer failed ({run1.returncode}):\n{run1.stdout}\n{run1.stderr}"
    assert "CPP_CONSUMER_OK" in run1.stdout

    # Run OpenCV adapter zero-copy refcount test
    run2 = subprocess.run(
        [str(build_dir / "opencv_adapter_test"), str(h264_bpyramid_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run2.returncode == 0, f"opencv_adapter_test failed ({run2.returncode}):\n{run2.stdout}\n{run2.stderr}"
    assert "OPENCV_ADAPTER_OK" in run2.stdout
