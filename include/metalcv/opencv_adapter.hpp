#pragma once

// Optional header-only OpenCV adapter providing true zero-copy cv::Mat views over
// metalcv::BufferSlot UMA memory with automatic refcounted BufferSlot lifetime.
//
// Define METALCV_WITH_OPENCV or ensure <opencv2/core.hpp> is on your include path.

#if defined(METALCV_WITH_OPENCV) || defined(__has_include)
#if defined(METALCV_WITH_OPENCV) || __has_include(<opencv2/core.hpp>)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include <opencv2/core.hpp>

#include "metalcv/buffer_pool.hpp"
#include "metalcv/metalcv.hpp"
#include "metalcv/types.hpp"

namespace metalcv {

// Custom cv::MatAllocator whose UMatData holds a shared_ptr<BufferSlot> and increments
// dlpack_refcount so the underlying MTLBuffer cannot be reclaimed by DualGateBufferPool
// until the very last shallow copy / ROI cv::Mat destructs.
class MetalMatAllocator final : public cv::MatAllocator {
public:
    static MetalMatAllocator& instance() {
        static MetalMatAllocator* inst = new MetalMatAllocator();
        return *inst;
    }

    cv::Mat wrap(const std::shared_ptr<BufferSlot>& slot,
                 int rows,
                 int cols,
                 int cv_type,
                 size_t byte_offset = 0,
                 size_t step_bytes = 0) const {
        if (!slot || rows <= 0 || cols <= 0) {
            return cv::Mat();
        }
        const size_t elem_size = static_cast<size_t>(CV_ELEM_SIZE(cv_type));
        size_t min_step = 0;
        if (!checked_mul_size(static_cast<size_t>(cols), elem_size, min_step)) {
            throw std::overflow_error("metalcv::MetalMatAllocator::wrap: min_step overflow");
        }
        const size_t actual_step = (step_bytes == 0) ? min_step : step_bytes;
        if (actual_step < min_step) {
            throw std::invalid_argument("metalcv::MetalMatAllocator::wrap: step_bytes < cols * elem_size");
        }
        size_t total_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(rows), actual_step, total_bytes)) {
            throw std::overflow_error("metalcv::MetalMatAllocator::wrap: total_bytes overflow");
        }
        if (byte_offset > slot->capacity_bytes() ||
            total_bytes > slot->capacity_bytes() - byte_offset) {
            throw std::out_of_range("metalcv::MetalMatAllocator::wrap: view exceeds BufferSlot capacity");
        }

        auto* holder = new SlotHolder{slot};
        slot->retain_dlpack();

        auto* u = new cv::UMatData(this);
        uchar* ptr = static_cast<uchar*>(slot->cpu_data()) + byte_offset;
        u->data = ptr;
        u->origdata = ptr;
        u->size = total_bytes;
        u->userdata = holder;

        cv::Mat mat;
        mat.flags = cv::Mat::MAGIC_VAL | (cv_type & cv::Mat::TYPE_MASK);
        if (actual_step == min_step) {
            mat.flags |= cv::Mat::CONTINUOUS_FLAG;
        }
        mat.dims = 2;
        mat.rows = rows;
        mat.cols = cols;
        mat.data = ptr;
        mat.datastart = ptr;
        mat.dataend = ptr + total_bytes;
        mat.datalimit = mat.dataend;
        mat.allocator = const_cast<MetalMatAllocator*>(this);
        mat.u = u;
        mat.size.p[0] = rows;
        mat.size.p[1] = cols;
        mat.step.p[0] = actual_step;
        mat.step.p[1] = elem_size;
        CV_XADD(&u->refcount, 1);
        return mat;
    }

    cv::UMatData* allocate(int dims,
                           const int* sizes,
                           int type,
                           void* data0,
                           size_t* step,
                           cv::AccessFlag flags,
                           cv::UMatUsageFlags usageFlags) const override {
        return cv::Mat::getStdAllocator()->allocate(dims, sizes, type, data0, step, flags, usageFlags);
    }

    bool allocate(cv::UMatData* u,
                  cv::AccessFlag accessFlags,
                  cv::UMatUsageFlags usageFlags) const override {
        return cv::Mat::getStdAllocator()->allocate(u, accessFlags, usageFlags);
    }

    void deallocate(cv::UMatData* u) const override {
        if (!u) return;
        CV_Assert(u->urefcount == 0);
        CV_Assert(u->refcount == 0);
        if (u->userdata != nullptr) {
            auto* holder = static_cast<SlotHolder*>(u->userdata);
            if (holder->slot) {
                holder->slot->release_dlpack();
            }
            delete holder;
            u->userdata = nullptr;
        }
        delete u;
    }

private:
    struct SlotHolder {
        std::shared_ptr<BufferSlot> slot;
    };

    MetalMatAllocator() = default;
    ~MetalMatAllocator() override = default;
};

inline int to_cv_type(DType dtype, PixelFormat format) {
    const int channels = static_cast<int>(channel_count(format));
    switch (dtype) {
        case DType::UINT8:
            return CV_MAKETYPE(CV_8U, channels);
        case DType::FLOAT16:
            return CV_MAKETYPE(CV_16F, channels);
        case DType::FLOAT32:
            return CV_MAKETYPE(CV_32F, channels);
    }
    throw std::invalid_argument("metalcv::to_cv_type: unsupported DType");
}

// Wrap a metalcv::Frame (must be HWC layout) as a zero-copy refcounted cv::Mat.
inline cv::Mat to_cv_mat(const Frame& frame) {
    if (frame.empty()) {
        return cv::Mat();
    }
    if (frame.layout() != Layout::HWC) {
        throw std::invalid_argument("metalcv::to_cv_mat requires Layout::HWC");
    }
    const int cv_type = to_cv_type(frame.dtype(), frame.format());
    return MetalMatAllocator::instance().wrap(
        frame.buffer(), frame.height(), frame.width(), cv_type, frame.desc().byte_offset);
}

}  // namespace metalcv

#endif  // defined(METALCV_WITH_OPENCV) || __has_include(<opencv2/core.hpp>)
#endif  // defined(METALCV_WITH_OPENCV) || defined(__has_include)
