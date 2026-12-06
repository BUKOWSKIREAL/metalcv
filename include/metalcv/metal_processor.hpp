#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "metalcv/buffer_pool.hpp"
#include "metalcv/types.hpp"

namespace metalcv {

// Pure C++ PIMPL interface to the fused Metal compute preprocessing pipeline.
// Converts CoreVideo IOSurface-backed CVPixelBuffers (NV12 8-bit, P010 10-bit HDR, BGRA fallback)
// directly into UMA MTLBuffers with fused clean-aperture crop, adaptive 4x4 antialiasing,
// YCbCr->RGB color matrix, HDR HLG/PQ->sRGB tone & gamut mapping, normalization, dtype conversion,
// and HWC/NCHW packing in a single GPU pass.
class MetalProcessor {
public:
    MetalProcessor();
    ~MetalProcessor();

    MetalProcessor(const MetalProcessor&) = delete;
    MetalProcessor& operator=(const MetalProcessor&) = delete;
    MetalProcessor(MetalProcessor&&) noexcept;
    MetalProcessor& operator=(MetalProcessor&&) noexcept;

    // Process-wide thread-safe shared MetalProcessor (avoids recompiling pipeline state per decoder).
    static MetalProcessor& shared();

    // Initialize MTLDevice, MTLCommandQueue, CVMetalTextureCache, and embedded metallib pipelines.
    // Idempotent; returns true on success.
    bool init();
    bool is_initialized() const noexcept;

    // Bridged id<MTLDevice> handle (nullptr if not initialized).
    void* mtl_device_handle() const noexcept;

    // Asynchronously enqueue fused preprocessing of `cv_pixel_buffer` into `dst_slot`
    // starting at element offset `dst_elem_offset` (in scalar elements of cfg.dtype).
    //
    // Ownership contract:
    // - `cv_pixel_buffer` (CVPixelBufferRef) is CFRetain'd synchronously and CFRelease'd
    //   inside the MTLCommandBuffer completion handler.
    // - If `sample_buffer_to_retain_until_complete` (CMSampleBufferRef) is non-null, it is
    //   likewise CFRetain'd synchronously and CFRelease'd on GPU completion (preventing
    //   VideoToolbox IOSurface pool starvation).
    // - `dst_slot.begin_gpu_work()` is called before commit and `dst_slot.end_gpu_work()`
    //   on GPU completion; `dst_slot`'s shared_ptr keepalive is captured if available.
    //
    // Returns a monotonically increasing completion ticket (> 0), or 0 on failure.
    uint64_t enqueue_frame(void* cv_pixel_buffer,
                           const PreprocessConfig& cfg,
                           BufferSlot& dst_slot,
                           size_t dst_elem_offset = 0,
                           void* sample_buffer_to_retain_until_complete = nullptr);

    uint64_t enqueue_frame(void* cv_pixel_buffer,
                           const PreprocessConfig& cfg,
                           const std::shared_ptr<BufferSlot>& dst_slot,
                           size_t dst_elem_offset = 0,
                           void* sample_buffer_to_retain_until_complete = nullptr);

    // Block until the command buffer corresponding to `ticket` has completed on the GPU.
    // Returns true on success (or ticket == 0), or false if the command buffer failed
    // (populating `out_error` if non-null).
    bool wait_ticket(uint64_t ticket, std::string* out_error = nullptr);

    // Block until all previously enqueued tickets have completed on the GPU.
    void wait_all();

    // Flush internal CVMetalTextureCache entries.
    void flush_cache();

    // Internal test hook: inject an asynchronous command buffer completion error on the next
    // `count` completed tickets (0 resets).
    void debug_inject_completion_error(
        int32_t count,
        const std::string& message = "Injected Metal command buffer error");

private:
    uint64_t enqueue_frame_internal(void* cv_pixel_buffer,
                                    const PreprocessConfig& cfg,
                                    BufferSlot& dst_slot,
                                    std::shared_ptr<BufferSlot> slot_keepalive,
                                    size_t dst_elem_offset,
                                    void* sample_buffer_to_retain_until_complete);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace metalcv
