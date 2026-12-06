#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "metalcv/types.hpp"

namespace metalcv {

// Pure C++ handle wrapping an Apple Silicon UMA MTLBuffer (MTLResourceStorageModeShared).
// Ownership of the underlying id<MTLBuffer> is held via a +1 retained opaque CFTypeRef
// and released in ~BufferSlot() (implemented in src/metal/buffer_pool.mm).
class BufferSlot : public std::enable_shared_from_this<BufferSlot> {
public:
    // Takes ownership of a +1 retained id<MTLBuffer> pointer (from __bridge_retained).
    BufferSlot(void* retained_mtl_buffer,
               void* cpu_ptr,
               size_t capacity_bytes,
               uint64_t slot_id = 0) noexcept;

    ~BufferSlot();

    BufferSlot(const BufferSlot&) = delete;
    BufferSlot& operator=(const BufferSlot&) = delete;
    BufferSlot(BufferSlot&&) = delete;
    BufferSlot& operator=(BufferSlot&&) = delete;

    // Bridged id<MTLBuffer> pointer (kDLMetal DLTensor.data MUST use this pointer).
    void* mtl_buffer_handle() const noexcept { return mtl_buffer_; }

    // CPU virtual address from [mtlBuffer contents] (kDLCPU DLTensor.data / cv::Mat / NumPy).
    void* cpu_data() const noexcept { return cpu_data_; }

    size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    uint64_t slot_id() const noexcept { return slot_id_; }

    // Pure C++ lock-free DLPack / BufferProtocol / cv::Mat refcounting.
    // MUST NEVER acquire the Python GIL (MLX calls DLPack deleter from Metal completion threads).
    void retain_dlpack() noexcept {
        dlpack_refcount_.fetch_add(1, std::memory_order_acq_rel);
    }

    void release_dlpack() noexcept {
        dlpack_refcount_.fetch_sub(1, std::memory_order_acq_rel);
    }

    int64_t dlpack_refcount() const noexcept {
        return dlpack_refcount_.load(std::memory_order_acquire);
    }

    // Track in-flight MetalProcessor command buffers writing into this slot.
    void begin_gpu_work() noexcept {
        gpu_in_flight_.fetch_add(1, std::memory_order_acq_rel);
    }

    void end_gpu_work() noexcept {
        gpu_in_flight_.fetch_sub(1, std::memory_order_acq_rel);
    }

    int64_t gpu_in_flight() const noexcept {
        return gpu_in_flight_.load(std::memory_order_acquire);
    }

    // Returns CFGetRetainCount((CFTypeRef)mtl_buffer_).
    // Equals 1 iff no external Metal consumer (e.g., PyTorch MPS MPSStream command buffer)
    // retains this MTLBuffer.
    int64_t metal_retain_count() const noexcept;

    // True when external refcounts & GPU gates permit reclamation
    // (DualGateBufferPool also verifies shared_ptr::use_count() == 1 under its mutex).
    bool is_reclaimable_external() const noexcept {
        return dlpack_refcount() == 0 && gpu_in_flight() == 0 && metal_retain_count() == 1;
    }

private:
    void* mtl_buffer_ = nullptr;
    void* cpu_data_ = nullptr;
    size_t capacity_bytes_ = 0;
    uint64_t slot_id_ = 0;
    std::atomic<int64_t> dlpack_refcount_{0};
    std::atomic<int64_t> gpu_in_flight_{0};
};

// Thread-safe Dual-Gate MTLBuffer Pool.
//
// A pooled slot is eligible for reuse ONLY when ALL gates pass under the pool mutex:
//   1. slot.use_count() == 1           (no Python Frame/Batch, prefetch item, DLPack, or cv::Mat holds it)
//   2. slot->dlpack_refcount() == 0    (all DLPack / buffer-protocol / cv::Mat exports released)
//   3. slot->gpu_in_flight() == 0      (MetalProcessor command buffers completed)
//   4. slot->metal_retain_count() == 1 (no PyTorch MPS / MLX GPU command buffer still retains MTLBuffer)
//
// If no existing slot is reclaimable, the pool allocates a fresh MTLBuffer (auto-growing,
// never overwriting an active slot).
class DualGateBufferPool {
public:
    static constexpr size_t kDefaultSoftMaxIdleBytes = 64u * 1024u * 1024u;

    // mtl_device: optional bridged id<MTLDevice> (nullptr uses MTLCreateSystemDefaultDevice()).
    explicit DualGateBufferPool(void* mtl_device = nullptr,
                                size_t soft_max_slots = 64,
                                size_t soft_max_idle_bytes = kDefaultSoftMaxIdleBytes);
    ~DualGateBufferPool();

    DualGateBufferPool(const DualGateBufferPool&) = delete;
    DualGateBufferPool& operator=(const DualGateBufferPool&) = delete;

    // Process-wide default pool shared by StreamDecoder and RandomAccessDecoder.
    static DualGateBufferPool& shared();

    // Acquire a slot with capacity_bytes() >= min_bytes.
    std::shared_ptr<BufferSlot> acquire(size_t min_bytes);

    // Return pool telemetry (total_slots, active_slots, reclaimed_count, allocated_count, total_bytes, idle_bytes).
    PoolStats stats() const;

    // Release all currently reclaimable idle slots back to the OS.
    void trim();

    void set_soft_max_slots(size_t max_slots);
    size_t soft_max_slots() const noexcept;

    // Configure soft budget on reclaimable idle bytes kept warm in the pool.
    // Excess idle slots are evicted eagerly on slot release (largest-mismatched-first while
    // preserving same-size reuse during active acquisition).
    void set_soft_max_idle_bytes(size_t max_idle_bytes);
    size_t soft_max_idle_bytes() const noexcept;

    // Maximum single MTLBuffer allocation supported by the Metal device (0 if unknown).
    size_t max_buffer_bytes() const noexcept;

    // Internal test hook: inject allocation failures on the next `count` acquire() calls (0 resets).
    void debug_set_fail_next_allocs(int32_t count) noexcept;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace metalcv
