#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metalcv/buffer_pool.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace metalcv {

namespace {

constexpr size_t kApplePageSize = 16384;
constexpr size_t kMinAllocBytes = 4096;

inline size_t align_up_page(size_t n) noexcept {
    size_t clamped = std::max<size_t>(n, kMinAllocBytes);
    return (clamped + (kApplePageSize - 1)) & ~(kApplePageSize - 1);
}

inline bool is_slot_reclaimable_locked(const std::shared_ptr<BufferSlot>& slot) noexcept {
    // All 4 Dual-Gate Reclamation invariants must pass simultaneously:
    //   1. Only the pool itself holds a std::shared_ptr<BufferSlot>
    //   2. All DLPack / Python buffer-protocol / cv::Mat exports have been released
    //   3. All MetalProcessor command buffers targeting this slot have completed
    //   4. No external Metal consumer (PyTorch MPSStream / MLX command buffer) retains id<MTLBuffer>
    return slot &&
           slot.use_count() == 1 &&
           slot->dlpack_refcount() == 0 &&
           slot->gpu_in_flight() == 0 &&
           slot->metal_retain_count() == 1;
}

inline bool is_slot_gpu_busy_only_locked(const std::shared_ptr<BufferSlot>& slot) noexcept {
    // CPU / Python / DLPack / cv::Mat already released this slot, and ONLY asynchronous
    // GPU work (our own command buffer or PyTorch MPS / MLX) is still finishing on it.
    return slot &&
           slot.use_count() == 1 &&
           slot->dlpack_refcount() == 0 &&
           (slot->gpu_in_flight() > 0 || slot->metal_retain_count() > 1);
}

}  // namespace

// -----------------------------------------------------------------------------
// BufferSlot
// -----------------------------------------------------------------------------

BufferSlot::BufferSlot(void* retained_mtl_buffer,
                       void* cpu_ptr,
                       size_t capacity_bytes,
                       uint64_t slot_id) noexcept
    : mtl_buffer_(retained_mtl_buffer),
      cpu_data_(cpu_ptr),
      capacity_bytes_(capacity_bytes),
      slot_id_(slot_id) {}

BufferSlot::~BufferSlot() {
    if (mtl_buffer_ != nullptr) {
        @autoreleasepool {
            id<MTLBuffer> owned = (__bridge_transfer id<MTLBuffer>)mtl_buffer_;
            (void)owned;
        }
        mtl_buffer_ = nullptr;
        cpu_data_ = nullptr;
    }
}

int64_t BufferSlot::metal_retain_count() const noexcept {
    if (mtl_buffer_ == nullptr) {
        return 0;
    }
    return static_cast<int64_t>(CFGetRetainCount(static_cast<CFTypeRef>(mtl_buffer_)));
}

// -----------------------------------------------------------------------------
// DualGateBufferPool
// -----------------------------------------------------------------------------

struct DualGateBufferPool::Impl {
    id<MTLDevice> device = nil;
    mutable std::mutex mutex;
    std::vector<std::shared_ptr<BufferSlot>> slots;
    size_t soft_max_slots = 64;
    uint64_t next_slot_id = 1;
    uint64_t reclaimed_count = 0;
    uint64_t allocated_count = 0;

    // Try to find the best-fit reclaimable slot under `mutex`.
    // Returns index into `slots`, or `npos` if none eligible.
    size_t find_best_reclaimable_locked(size_t min_bytes, size_t ideal_bytes) const noexcept {
        constexpr size_t kNpos = std::numeric_limits<size_t>::max();
        size_t best_idx = kNpos;
        size_t best_cap = std::numeric_limits<size_t>::max();
        // Avoid pinning a massive batch buffer to a tiny single-frame request when under soft cap.
        const size_t max_preferred = std::max<size_t>(min_bytes * 4, 4u * 1024u * 1024u);
        size_t fallback_idx = kNpos;
        size_t fallback_cap = std::numeric_limits<size_t>::max();

        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& s = slots[i];
            if (!s) {
                continue;
            }
            const size_t cap = s->capacity_bytes();
            if (cap < min_bytes) {
                continue;
            }
            // Fast cheap gates before calling CFGetRetainCount().
            if (s.use_count() != 1 || s->dlpack_refcount() != 0 || s->gpu_in_flight() != 0) {
                continue;
            }
            // Skip oversized slots that cannot beat our current candidate before CFGetRetainCount().
            if (cap <= max_preferred) {
                if (cap >= best_cap) {
                    continue;
                }
            } else if (best_idx != kNpos || cap >= fallback_cap) {
                continue;
            }
            if (s->metal_retain_count() != 1) {
                continue;
            }
            if (cap == ideal_bytes) {
                return i;  // Exact page-aligned match — optimal, stop immediately!
            }
            if (cap <= max_preferred) {
                best_cap = cap;
                best_idx = i;
            } else {
                fallback_cap = cap;
                fallback_idx = i;
            }
        }
        if (best_idx != kNpos) {
            return best_idx;
        }
        // Only fall back to oversized buffers if we are already at/above the soft slot cap.
        if (fallback_idx != kNpos && slots.size() >= soft_max_slots) {
            return fallback_idx;
        }
        return kNpos;
    }

    // Evict excess idle reclaimable slots if pool temporarily grew past soft_max_slots
    // (e.g. after `[f for f in cap]` list accumulation was subsequently freed).
    void evict_excess_idle_locked(size_t keep_index) {
        if (slots.size() <= soft_max_slots) {
            return;
        }
        @autoreleasepool {
            size_t i = 0;
            while (i < slots.size() && slots.size() > soft_max_slots) {
                if (i != keep_index && is_slot_reclaimable_locked(slots[i])) {
                    if (keep_index == slots.size() - 1) {
                        keep_index = i;
                    }
                    slots[i] = std::move(slots.back());
                    slots.pop_back();
                } else {
                    ++i;
                }
            }
        }
    }

    // Evict one undersized idle slot when at soft cap so we don't accumulate stale small buffers.
    void evict_one_undersized_idle_locked(size_t min_bytes) {
        if (slots.size() < soft_max_slots) {
            return;
        }
        @autoreleasepool {
            for (size_t i = 0; i < slots.size(); ++i) {
                if (is_slot_reclaimable_locked(slots[i]) &&
                    slots[i]->capacity_bytes() < min_bytes) {
                    slots[i] = std::move(slots.back());
                    slots.pop_back();
                    return;
                }
            }
        }
    }

    bool has_gpu_busy_only_slot_locked(size_t min_bytes) const noexcept {
        for (const auto& s : slots) {
            if (s->capacity_bytes() >= min_bytes && is_slot_gpu_busy_only_locked(s)) {
                return true;
            }
        }
        return false;
    }
};

DualGateBufferPool::DualGateBufferPool(void* mtl_device, size_t soft_max_slots)
    : impl_(std::make_unique<Impl>()) {
    impl_->soft_max_slots = std::max<size_t>(soft_max_slots, 1);
    @autoreleasepool {
        if (mtl_device != nullptr) {
            impl_->device = (__bridge id<MTLDevice>)mtl_device;
        } else {
            impl_->device = MTLCreateSystemDefaultDevice();
        }
    }
}

DualGateBufferPool::~DualGateBufferPool() {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        @autoreleasepool {
            impl_->slots.clear();
            impl_->device = nil;
        }
    }
}

DualGateBufferPool& DualGateBufferPool::shared() {
    static DualGateBufferPool* instance = new DualGateBufferPool(nullptr, 144);
    return *instance;
}

std::shared_ptr<BufferSlot> DualGateBufferPool::acquire(size_t min_bytes) {
    constexpr size_t kNpos = std::numeric_limits<size_t>::max();
    const size_t required = std::max<size_t>(min_bytes, 1);
    const size_t alloc_bytes = align_up_page(required);

    id<MTLDevice> device = nil;
    uint64_t new_slot_id = 0;

    {
        std::unique_lock<std::mutex> lock(impl_->mutex);

        // Fast path: reclaim an idle slot that passes all 4 Dual-Gate checks.
        size_t idx = impl_->find_best_reclaimable_locked(required, alloc_bytes);
        if (idx != kNpos) {
            std::shared_ptr<BufferSlot> reused = impl_->slots[idx];
            impl_->reclaimed_count++;
            impl_->evict_excess_idle_locked(idx);
            return reused;
        }

        // If at or above soft cap and there are GPU-in-flight-only slots (already released by
        // CPU/Python, waiting on PyTorch MPS / MLX / MetalProcessor GPU completion), apply brief
        // backpressure so active GPU work finishes and slots can be reclaimed instead of OOMing.
        // Note: if ALL slots are still held by CPU/Python (e.g. `[f for f in cap]`), we do NOT
        // wait (which would deadlock) — we immediately allocate a fresh slot below.
        if (impl_->slots.size() >= impl_->soft_max_slots &&
            impl_->has_gpu_busy_only_slot_locked(required)) {
            constexpr int kMaxWaitIters = 200;  // up to ~50 ms brief GPU backpressure
            for (int iter = 0; iter < kMaxWaitIters; ++iter) {
                lock.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(250));
                lock.lock();

                idx = impl_->find_best_reclaimable_locked(required, alloc_bytes);
                if (idx != kNpos) {
                    std::shared_ptr<BufferSlot> reused = impl_->slots[idx];
                    impl_->reclaimed_count++;
                    impl_->evict_excess_idle_locked(idx);
                    return reused;
                }
                if (!impl_->has_gpu_busy_only_slot_locked(required)) {
                    break;
                }
            }
        }

        // Evict one undersized idle slot if we're at cap before allocating a larger one.
        impl_->evict_one_undersized_idle_locked(required);

        device = impl_->device;
        new_slot_id = impl_->next_slot_id++;
    }

    if (device == nil) {
        throw std::runtime_error("metalcv::DualGateBufferPool: no Metal device available");
    }

    // Allocate outside mutex inside @autoreleasepool so no autoreleased references linger
    // and inflate CFGetRetainCount above 1.
    void* retained_buf = nullptr;
    void* cpu_ptr = nullptr;
    size_t actual_cap = 0;
    @autoreleasepool {
        id<MTLBuffer> buf = [device newBufferWithLength:alloc_bytes
                                                options:MTLResourceStorageModeShared];
        if (buf == nil) {
            throw std::runtime_error(
                "metalcv::DualGateBufferPool: failed to allocate MTLBuffer of " +
                std::to_string(alloc_bytes) + " bytes");
        }
        cpu_ptr = [buf contents];
        actual_cap = static_cast<size_t>([buf length]);
        retained_buf = (__bridge_retained void*)buf;
    }

    auto slot = std::make_shared<BufferSlot>(retained_buf, cpu_ptr, actual_cap, new_slot_id);

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->slots.push_back(slot);
        impl_->allocated_count++;
    }

    return slot;
}

PoolStats DualGateBufferPool::stats() const {
    PoolStats st{};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    st.total_slots = impl_->slots.size();
    st.reclaimed_count = impl_->reclaimed_count;
    st.allocated_count = impl_->allocated_count;
    for (const auto& s : impl_->slots) {
        if (!s) continue;
        st.total_bytes += s->capacity_bytes();
        if (!is_slot_reclaimable_locked(s)) {
            st.active_slots++;
        }
    }
    return st;
}

void DualGateBufferPool::trim() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    @autoreleasepool {
        auto it = std::remove_if(
            impl_->slots.begin(),
            impl_->slots.end(),
            [](const std::shared_ptr<BufferSlot>& s) {
                return is_slot_reclaimable_locked(s);
            });
        impl_->slots.erase(it, impl_->slots.end());
    }
}

void DualGateBufferPool::set_soft_max_slots(size_t max_slots) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->soft_max_slots = std::max<size_t>(max_slots, 1);
}

size_t DualGateBufferPool::soft_max_slots() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->soft_max_slots;
}

}  // namespace metalcv
