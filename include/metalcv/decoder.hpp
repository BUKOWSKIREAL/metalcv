#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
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

// Sequential video decoder backed by AVAssetReader / Direct VT + MetalProcessor.
//
// Thread safety: an instance may safely be queried concurrently for metadata/status
// (`info()`, `config()`, `is_opened()`, `last_error()`, `current_frame_index()`,
// `current_pos_msec()`, `frame_timestamp()`) or stopped via `close()` while another thread
// is calling `read_next()`, `seek_frame()`, or `seek_msec()`. Concurrent decode/seek/open
// operations on the same instance are serialized internally.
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

    VideoInfo info() const;
    PreprocessConfig config() const;

    // Pop next prefetched frame and wait for its Metal completion ticket.
    // Returns false at EOF, on error (see `last_error()`), or if decoder is closed.
    bool read_next(std::shared_ptr<BufferSlot>& out_slot, TensorDesc& out_desc);

    // Seek to 0-based frame index and restart prefetching.
    bool seek_frame(int64_t frame_idx);

    // Seek to presentation timestamp in milliseconds (VFR- and edit-list-aware).
    bool seek_msec(double msec);

    // 0-based index of the next frame to be returned (0 right after open).
    int64_t current_frame_index() const noexcept;

    // Current presentation position in milliseconds (OpenCV CAP_PROP_POS_MSEC semantics:
    // timestamp of the most recently decoded frame, or the target frame right after open/seek).
    double current_pos_msec() const noexcept;

    // Presentation [start_sec, end_sec] for a 0-based visible frame index (supports negative indices).
    std::pair<double, double> frame_timestamp(int64_t frame_idx) const;

    void close();
    bool is_opened() const noexcept;
    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// High-speed random-access batch decoder backed by AVSampleCursor + AVSampleBufferGenerator +
// persistent VTDecompressionSession with intra-GOP resume and dual non-reference B-frame skipping.
//
// Thread safety: `info()`, `frame_count()`, `is_opened()`, `last_error()`, `frame_timestamp()`,
// and `frame_timestamps()` are thread-safe and return consistent snapshots. Concurrent
// `get_batch()`, `open()`, and `close()` calls on the same instance are serialized internally.
class RandomAccessDecoder {
public:
    RandomAccessDecoder();
    ~RandomAccessDecoder();

    RandomAccessDecoder(const RandomAccessDecoder&) = delete;
    RandomAccessDecoder& operator=(const RandomAccessDecoder&) = delete;
    RandomAccessDecoder(RandomAccessDecoder&&) noexcept;
    RandomAccessDecoder& operator=(RandomAccessDecoder&&) noexcept;

    bool open(const std::string& path);

    VideoInfo info() const;
    int64_t frame_count() const noexcept;

    // Presentation [start_sec, end_sec] in seconds for a visible frame index (supports negative
    // Python indices; honors edit lists and VFR sample timing).
    // Throws std::out_of_range if index is outside [-frame_count(), frame_count() - 1],
    // or std::runtime_error if decoder is closed.
    std::pair<double, double> frame_timestamp(int64_t index) const;
    std::vector<std::pair<double, double>> frame_timestamps(const std::vector<int64_t>& indices) const;

    // Decode arbitrary frame indices (supports negative Python indices, unsorted order,
    // and duplicates) into a SINGLE contiguous MTLBuffer of shape (B, H, W, C) or (B, C, H, W)
    // in the caller's requested order.
    // Throws std::out_of_range if any index is outside [-frame_count(), frame_count() - 1],
    // std::invalid_argument on invalid PreprocessConfig, or std::runtime_error on decode failure.
    BatchResult get_batch(const std::vector<int64_t>& indices,
                          const PreprocessConfig& cfg = PreprocessConfig{});

    void close();
    bool is_opened() const noexcept;
    std::string last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace metalcv
