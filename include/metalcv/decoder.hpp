#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "metalcv/buffer_pool.hpp"
#include "metalcv/types.hpp"

namespace metalcv {

// Registers Apple supplemental VideoToolbox decoders (e.g., VP9) once per process.
// Safe to call concurrently from multiple threads.
void init_videotoolbox_once();

// Probes hardware decode support via VTIsHardwareDecodeSupported after calling
// init_videotoolbox_once().
CodecSupport probe_codec_support();

struct BatchResult {
    std::shared_ptr<BufferSlot> buffer;
    TensorDesc desc;
    // Resolved non-negative frame indices in caller-requested order.
    std::vector<int64_t> indices;
};

// Sequential video decoder backed by AVAssetReader + background prefetch thread + MetalProcessor.
class StreamDecoder {
public:
    StreamDecoder();
    ~StreamDecoder();

    StreamDecoder(const StreamDecoder&) = delete;
    StreamDecoder& operator=(const StreamDecoder&) = delete;
    StreamDecoder(StreamDecoder&&) noexcept;
    StreamDecoder& operator=(StreamDecoder&&) noexcept;

    bool open(const std::string& path,
              const PreprocessConfig& cfg = PreprocessConfig{},
              int32_t prefetch_depth = 4);

    const VideoInfo& info() const;
    const PreprocessConfig& config() const;

    // Pop next prefetched frame and wait for its Metal completion ticket.
    // Returns false at EOF or if decoder is closed.
    bool read_next(std::shared_ptr<BufferSlot>& out_slot, TensorDesc& out_desc);

    // Seek to 0-based frame index and restart prefetching.
    bool seek_frame(int64_t frame_idx);

    // 0-based index of the next frame to be returned (0 right after open).
    int64_t current_frame_index() const noexcept;

    void close();
    bool is_opened() const noexcept;
    const std::string& last_error() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-speed random-access batch decoder backed by AVSampleCursor + AVSampleBufferGenerator +
// persistent VTDecompressionSession with intra-GOP resume and dual non-reference B-frame skipping.
class RandomAccessDecoder {
public:
    RandomAccessDecoder();
    ~RandomAccessDecoder();

    RandomAccessDecoder(const RandomAccessDecoder&) = delete;
    RandomAccessDecoder& operator=(const RandomAccessDecoder&) = delete;
    RandomAccessDecoder(RandomAccessDecoder&&) noexcept;
    RandomAccessDecoder& operator=(RandomAccessDecoder&&) noexcept;

    bool open(const std::string& path);

    const VideoInfo& info() const;
    int64_t frame_count() const noexcept;

    // Decode arbitrary frame indices (supports negative Python indices, unsorted order,
    // and duplicates) into a SINGLE contiguous MTLBuffer of shape (B, H, W, C) or (B, C, H, W)
    // in the caller's requested order.
    // Throws std::out_of_range if any index is outside [-frame_count(), frame_count() - 1],
    // or std::runtime_error if decoder is closed or decode fails.
    BatchResult get_batch(const std::vector<int64_t>& indices,
                          const PreprocessConfig& cfg = PreprocessConfig{});

    void close();
    bool is_opened() const noexcept;
    const std::string& last_error() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace metalcv
