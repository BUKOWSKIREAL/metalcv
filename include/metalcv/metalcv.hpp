#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "metalcv/buffer_pool.hpp"
#include "metalcv/decoder.hpp"
#include "metalcv/types.hpp"

namespace metalcv {

// Pure C++ zero-copy single-frame container owning a refcounted UMA BufferSlot.
class Frame {
public:
    Frame() = default;
    Frame(std::shared_ptr<BufferSlot> buffer, TensorDesc desc) noexcept
        : buffer_(std::move(buffer)), desc_(std::move(desc)) {}

    bool empty() const noexcept { return !buffer_ || desc_.nbytes == 0; }

    void* data() const noexcept {
        if (!buffer_) return nullptr;
        return static_cast<uint8_t*>(buffer_->cpu_data()) + desc_.byte_offset;
    }

    void* mtl_buffer_handle() const noexcept {
        return buffer_ ? buffer_->mtl_buffer_handle() : nullptr;
    }

    const TensorDesc& desc() const noexcept { return desc_; }
    const std::shared_ptr<BufferSlot>& buffer() const noexcept { return buffer_; }

    int32_t height() const noexcept {
        if (desc_.shape.size() < 3) return 0;
        return static_cast<int32_t>(desc_.layout == Layout::HWC ? desc_.shape[0] : desc_.shape[1]);
    }

    int32_t width() const noexcept {
        if (desc_.shape.size() < 3) return 0;
        return static_cast<int32_t>(desc_.layout == Layout::HWC ? desc_.shape[1] : desc_.shape[2]);
    }

    int32_t channels() const noexcept {
        if (desc_.shape.size() < 3) return 0;
        return static_cast<int32_t>(desc_.layout == Layout::HWC ? desc_.shape[2] : desc_.shape[0]);
    }

    DType dtype() const noexcept { return desc_.dtype; }
    PixelFormat format() const noexcept { return desc_.format; }
    Layout layout() const noexcept { return desc_.layout; }
    size_t nbytes() const noexcept { return desc_.nbytes; }

private:
    std::shared_ptr<BufferSlot> buffer_;
    TensorDesc desc_;
};

// Pure C++ zero-copy contiguous batch container owning a single UMA BufferSlot.
class Batch {
public:
    Batch() = default;
    Batch(std::shared_ptr<BufferSlot> buffer,
          TensorDesc desc,
          std::vector<int64_t> indices) noexcept
        : buffer_(std::move(buffer)), desc_(std::move(desc)), indices_(std::move(indices)) {}

    explicit Batch(BatchResult result) noexcept
        : buffer_(std::move(result.buffer)),
          desc_(std::move(result.desc)),
          indices_(std::move(result.indices)) {}

    bool empty() const noexcept { return !buffer_ || desc_.nbytes == 0; }

    int64_t size() const noexcept {
        return desc_.shape.empty() ? 0 : desc_.shape[0];
    }

    void* data() const noexcept {
        if (!buffer_) return nullptr;
        return static_cast<uint8_t*>(buffer_->cpu_data()) + desc_.byte_offset;
    }

    void* mtl_buffer_handle() const noexcept {
        return buffer_ ? buffer_->mtl_buffer_handle() : nullptr;
    }

    const TensorDesc& desc() const noexcept { return desc_; }
    const std::shared_ptr<BufferSlot>& buffer() const noexcept { return buffer_; }
    const std::vector<int64_t>& indices() const noexcept { return indices_; }
    size_t nbytes() const noexcept { return desc_.nbytes; }

private:
    std::shared_ptr<BufferSlot> buffer_;
    TensorDesc desc_;
    std::vector<int64_t> indices_;
};

// Pure C++ user-facing sequential video capture (cv::VideoCapture-style API).
// Thread-safe for concurrent metadata/error queries and `release()` alongside `read()`/`seek()`;
// concurrent `read()`/`seek()`/`open()` calls on the same instance are serialized internally.
class VideoCapture {
public:
    VideoCapture();
    explicit VideoCapture(const std::string& path,
                          const PreprocessConfig& cfg = PreprocessConfig{},
                          int32_t prefetch_depth = 4);
    ~VideoCapture();

    VideoCapture(const VideoCapture&) = delete;
    VideoCapture& operator=(const VideoCapture&) = delete;
    VideoCapture(VideoCapture&&) noexcept;
    VideoCapture& operator=(VideoCapture&&) noexcept;

    bool open(const std::string& path,
              const PreprocessConfig& cfg = PreprocessConfig{},
              int32_t prefetch_depth = 4);

    bool is_opened() const noexcept;
    bool read(Frame& out_frame);
    bool seek(int64_t frame_idx);
    bool seek_msec(double msec);
    void release();

    VideoInfo info() const;
    PreprocessConfig config() const;
    int64_t current_frame_index() const noexcept;
    double current_pos_msec() const noexcept;
    std::pair<double, double> frame_timestamp(int64_t frame_idx) const;
    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Pure C++ user-facing random-access video reader (decord.VideoReader-style API).
// Thread-safe for concurrent metadata/timestamp/error queries and serialized `get_batch()`/`close()`.
class VideoReader {
public:
    VideoReader();
    explicit VideoReader(const std::string& path,
                         const PreprocessConfig& default_cfg = PreprocessConfig{});
    ~VideoReader();

    VideoReader(const VideoReader&) = delete;
    VideoReader& operator=(const VideoReader&) = delete;
    VideoReader(VideoReader&&) noexcept;
    VideoReader& operator=(VideoReader&&) noexcept;

    bool open(const std::string& path,
              const PreprocessConfig& default_cfg = PreprocessConfig{});

    bool is_opened() const noexcept;
    int64_t size() const noexcept;
    VideoInfo info() const;
    PreprocessConfig default_config() const;

    Batch get_batch(const std::vector<int64_t>& indices);
    Batch get_batch(const std::vector<int64_t>& indices, const PreprocessConfig& cfg);

    Frame get_frame(int64_t index);
    Frame get_frame(int64_t index, const PreprocessConfig& cfg);

    std::pair<double, double> frame_timestamp(int64_t index) const;
    std::vector<std::pair<double, double>> frame_timestamps(const std::vector<int64_t>& indices) const;

    void close();
    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Convenience helpers.
inline CodecSupport probe_codecs() {
    return probe_codec_support();
}

inline PoolStats pool_stats() {
    return DualGateBufferPool::shared().stats();
}

}  // namespace metalcv
