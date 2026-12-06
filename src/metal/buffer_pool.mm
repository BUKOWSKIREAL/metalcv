#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metalcv/buffer_pool.hpp"

#include <algorithm>
#include <atomic>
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
    size_t max_buffer_length = 0;
    mutable std::mutex mutex;
    std::vector<std::shared_ptr<BufferSlot>> slots;
    size_t soft_max_slots = 64;
    size_t soft_max_idle_bytes = DualGateBufferPool::kDefaultSoftMaxIdleBytes;
    std::atomic<size_t> total_bytes_approx{0};
    std::atomic<size_t> total_slots_approx{0};
    std::atomic<size_t> soft_max_idle_bytes_atomic{DualGateBufferPool::kDefaultSoftMaxIdleBytes};
    std::atomic<size_t> soft_max_slots_atomic{64};
    std::atomic<int32_t> debug_fail_next_allocs{0};
    uint64_t next_slot_id = 1;
    uint64_t reclaimed_count = 0;
    uint64_t allocated_count = 0;

    void sync_approx_counters_locked() noexcept {
        size_t total = 0;
        for (const auto& s : slots) {
            if (s) {
                total += s->capacity_bytes();
            }
        }
        total_bytes_approx.store(total, std::memory_order_release);
        total_slots_approx.store(slots.size(), std::memory_order_release);
    }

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
            sync_approx_counters_locked();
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
                    sync_approx_counters_locked();
                    return;
                }
            }
        }
    }

    // Evict excess reclaimable idle slots when total idle bytes exceed soft_max_idle_bytes.
    // Prioritizes evicting mismatched-size & largest buffers first so same-size consecutive
    // workloads preserve reuse while mixed-resolution workloads promptly shed large idle blocks.
    // Note: any slot already copied into a caller's shared_ptr has use_count() >= 2, so
    // is_slot_reclaimable_locked() automatically protects it from eviction.
    void evict_excess_idle_bytes_locked(size_t preferred_bytes) {
        size_t idle_bytes = 0;
        for (const auto& s : slots) {
            if (is_slot_reclaimable_locked(s)) {
                idle_bytes += s->capacity_bytes();
            }
        }
        if (idle_bytes <= soft_max_idle_bytes) {
            return;
        }

        struct Candidate {
            size_t index;
            size_t cap;
            bool matches_preferred;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            if (is_slot_reclaimable_locked(slots[i])) {
                const size_t cap = slots[i]->capacity_bytes();
                candidates.push_back(Candidate{i, cap, preferred_bytes > 0 && cap == preferred_bytes});
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.matches_preferred != b.matches_preferred) {
                return !a.matches_preferred;  // evict mismatched sizes first
            }
            return a.cap > b.cap;  // evict largest idle buffers first
        });

        std::vector<uint8_t> remove_mask(slots.size(), 0);
        for (const Candidate& c : candidates) {
            if (idle_bytes <= soft_max_idle_bytes) {
                break;
            }
            remove_mask[c.index] = 1;
            idle_bytes = (idle_bytes > c.cap) ? (idle_bytes - c.cap) : 0;
        }

        @autoreleasepool {
            size_t write = 0;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (!remove_mask[i]) {
                    if (write != i) {
                        slots[write] = std::move(slots[i]);
                    }
                    ++write;
                }
            }
            slots.resize(write);
            sync_approx_counters_locked();
        }
    }

    void on_slot_released() noexcept {
        // Lock-free fast path: skip locking when total pooled bytes and slots are within budget.
        if (total_bytes_approx.load(std::memory_order_acquire) <=
                soft_max_idle_bytes_atomic.load(std::memory_order_acquire) &&
            total_slots_approx.load(std::memory_order_acquire) <=
                soft_max_slots_atomic.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        evict_excess_idle_locked(std::numeric_limits<size_t>::max());
        evict_excess_idle_bytes_locked(0);
    }

    struct PoolLease {
        std::weak_ptr<Impl> pool;
        std::shared_ptr<BufferSlot> slot;

        PoolLease(std::weak_ptr<Impl> p, std::shared_ptr<BufferSlot> s) noexcept
            : pool(std::move(p)), slot(std::move(s)) {}
        PoolLease(const PoolLease&) = delete;
        PoolLease& operator=(const PoolLease&) = delete;
        PoolLease(PoolLease&&) = delete;
        PoolLease& operator=(PoolLease&&) = delete;

        ~PoolLease() {
            // Drop the caller's BufferSlot refcount BEFORE checking/evicting in the pool so
            // is_slot_reclaimable_locked() sees real_slot.use_count() == 1.
            // Pure C++ / Obj-C only — NEVER touches Python or acquires the GIL.
            slot.reset();
            if (auto p = pool.lock()) {
                p->on_slot_released();
            }
        }
    };

    static std::shared_ptr<BufferSlot> make_leased_slot(
        const std::shared_ptr<Impl>& impl,
        std::shared_ptr<BufferSlot> real_slot) {
        BufferSlot* raw = real_slot.get();
        auto lease = std::make_shared<PoolLease>(impl, std::move(real_slot));
        return std::shared_ptr<BufferSlot>(std::move(lease), raw);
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

DualGateBufferPool::DualGateBufferPool(void* mtl_device,
                                       size_t soft_max_slots,
                                       size_t soft_max_idle_bytes)
    : impl_(std::make_shared<Impl>()) {
    impl_->soft_max_slots = std::max<size_t>(soft_max_slots, 1);
    impl_->soft_max_idle_bytes = soft_max_idle_bytes;
    impl_->soft_max_slots_atomic.store(impl_->soft_max_slots, std::memory_order_relaxed);
    impl_->soft_max_idle_bytes_atomic.store(impl_->soft_max_idle_bytes, std::memory_order_relaxed);
    @autoreleasepool {
        if (mtl_device != nullptr) {
            impl_->device = (__bridge id<MTLDevice>)mtl_device;
        } else {
            impl_->device = MTLCreateSystemDefaultDevice();
        }
        if (impl_->device != nil) {
            impl_->max_buffer_length = static_cast<size_t>([impl_->device maxBufferLength]);
        }
    }
}

DualGateBufferPool::~DualGateBufferPool() {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        @autoreleasepool {
            impl_->slots.clear();
            impl_->sync_approx_counters_locked();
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
    if (required > std::numeric_limits<size_t>::max() - (kApplePageSize - 1)) {
        throw std::runtime_error(
            "metalcv::DualGateBufferPool: requested allocation size overflows size_t");
    }
    const size_t alloc_bytes = align_up_page(required);

    {
        int32_t expected = impl_->debug_fail_next_allocs.load(std::memory_order_acquire);
        while (expected > 0) {
            if (impl_->debug_fail_next_allocs.compare_exchange_weak(
                    expected, expected - 1,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                throw std::runtime_error(
                    "metalcv::DualGateBufferPool: injected allocation failure for testing");
            }
        }
    }

    if (impl_->max_buffer_length > 0 && alloc_bytes > impl_->max_buffer_length) {
        throw std::runtime_error(
            "metalcv::DualGateBufferPool: requested " + std::to_string(alloc_bytes) +
            " bytes exceeds MTLDevice.maxBufferLength (" +
            std::to_string(impl_->max_buffer_length) + " bytes)");
    }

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
            impl_->evict_excess_idle_bytes_locked(alloc_bytes);
            lock.unlock();
            return Impl::make_leased_slot(impl_, std::move(reused));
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
                    impl_->evict_excess_idle_bytes_locked(alloc_bytes);
                    lock.unlock();
                    return Impl::make_leased_slot(impl_, std::move(reused));
                }
                if (!impl_->has_gpu_busy_only_slot_locked(required)) {
                    break;
                }
            }
        }

        // Evict one undersized idle slot if we're at cap, and enforce idle byte budget before
        // allocating a fresh MTLBuffer (reclaims stale oversized buffers on resolution switches).
        impl_->evict_one_undersized_idle_locked(required);
        impl_->evict_excess_idle_bytes_locked(alloc_bytes);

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
        impl_->sync_approx_counters_locked();
    }

    return Impl::make_leased_slot(impl_, std::move(slot));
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
        if (is_slot_reclaimable_locked(s)) {
            st.idle_bytes += s->capacity_bytes();
        } else {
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
        impl_->sync_approx_counters_locked();
    }
}

void DualGateBufferPool::set_soft_max_slots(size_t max_slots) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->soft_max_slots = std::max<size_t>(max_slots, 1);
    impl_->soft_max_slots_atomic.store(impl_->soft_max_slots, std::memory_order_release);
    impl_->evict_excess_idle_locked(std::numeric_limits<size_t>::max());
}

size_t DualGateBufferPool::soft_max_slots() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->soft_max_slots;
}

void DualGateBufferPool::set_soft_max_idle_bytes(size_t max_idle_bytes) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->soft_max_idle_bytes = max_idle_bytes;
    impl_->soft_max_idle_bytes_atomic.store(max_idle_bytes, std::memory_order_release);
    impl_->evict_excess_idle_bytes_locked(0);
}

size_t DualGateBufferPool::soft_max_idle_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->soft_max_idle_bytes;
}

size_t DualGateBufferPool::max_buffer_bytes() const noexcept {
    return impl_ ? impl_->max_buffer_length : 0;
}

void DualGateBufferPool::debug_set_fail_next_allocs(int32_t count) noexcept {
    if (!impl_) return;
    impl_->debug_fail_next_allocs.store(count > 0 ? count : 0, std::memory_order_release);
}

}  // namespace metalcv
