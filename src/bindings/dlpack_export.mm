#include <Python.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "metalcv/buffer_pool.hpp"
#include "metalcv/types.hpp"

namespace nb = nanobind;

namespace metalcv {
namespace bindings {

namespace {

// ---------------------------------------------------------------------------
// Standard DLPack v1.0 & Legacy C ABI Structs (self-contained, no macro clash)
// ---------------------------------------------------------------------------
enum DLDeviceType : int32_t {
    kDLCPU = 1,
    kDLMetal = 8,
};

struct DLDevice {
    int32_t device_type;
    int32_t device_id;
};

enum DLDataTypeCode : uint8_t {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
};

struct DLDataType {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
};

struct DLTensor {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};

struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
};

struct DLPackVersion {
    uint32_t major;
    uint32_t minor;
};

struct DLManagedTensorVersioned {
    DLPackVersion version;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensorVersioned* self);
    uint64_t flags;
    DLTensor dl_tensor;
};

static_assert(sizeof(DLDevice) == 8, "DLDevice ABI size mismatch");
static_assert(sizeof(DLDataType) == 4, "DLDataType ABI size mismatch");
static_assert(sizeof(DLTensor) == 48, "DLTensor ABI size mismatch");
static_assert(sizeof(DLManagedTensor) == 64, "DLManagedTensor ABI size mismatch");
static_assert(sizeof(DLPackVersion) == 8, "DLPackVersion ABI size mismatch");
static_assert(sizeof(DLManagedTensorVersioned) == 80, "DLManagedTensorVersioned ABI size mismatch");

constexpr uint64_t kDLPackFlagIsCopied = 1ULL << 1;

constexpr const char* kLegacyCapsuleName = "dltensor";
constexpr const char* kVersionedCapsuleName = "dltensor_versioned";

inline DLDataType to_dl_dtype(DType dt) noexcept {
    switch (dt) {
        case DType::UINT8:
            return DLDataType{kDLUInt, 8, 1};
        case DType::FLOAT16:
            return DLDataType{kDLFloat, 16, 1};
        case DType::FLOAT32:
            return DLDataType{kDLFloat, 32, 1};
    }
    return DLDataType{kDLUInt, 8, 1};
}

inline const char* to_pep3118_format(DType dt) noexcept {
    switch (dt) {
        case DType::UINT8:
            return "B";
        case DType::FLOAT16:
            return "e";
        case DType::FLOAT32:
            return "f";
    }
    return "B";
}

inline int32_t to_dl_device_type(Device dev) noexcept {
    return dev == Device::CPU ? kDLCPU : kDLMetal;
}

inline bool is_c_contiguous(const std::vector<int64_t>& shape,
                            const std::vector<int64_t>& strides) noexcept {
    if (shape.size() != strides.size()) return false;
    int64_t numel = 1;
    for (int64_t d : shape) {
        if (d <= 0) return true;
        numel *= d;
    }
    (void)numel;
    int64_t expected = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] > 1) {
            if (strides[i] != expected) return false;
            expected *= shape[i];
        }
    }
    return true;
}

inline bool is_f_contiguous(const std::vector<int64_t>& shape,
                            const std::vector<int64_t>& strides) noexcept {
    if (shape.size() != strides.size()) return false;
    for (int64_t d : shape) {
        if (d <= 0) return true;
    }
    int64_t expected = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] > 1) {
            if (strides[i] != expected) return false;
            expected *= shape[i];
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Pure C++ Combined DLPack Allocations (NEVER touches Python or acquires GIL!)
// Single heap allocation per export with inline shape/strides for ndim <= 8.
// ---------------------------------------------------------------------------
constexpr size_t kInlineMaxDims = 8u;

struct DLPackShapeStorage {
    size_t ndim = 0;
    int64_t inline_shape[kInlineMaxDims]{};
    int64_t inline_strides[kInlineMaxDims]{};
    std::vector<int64_t> overflow_shape;
    std::vector<int64_t> overflow_strides;

    void init(const std::vector<int64_t>& sh, const std::vector<int64_t>& st) {
        ndim = sh.size();
        if (ndim <= kInlineMaxDims) {
            for (size_t i = 0; i < ndim; ++i) {
                inline_shape[i] = sh[i];
                inline_strides[i] = (i < st.size()) ? st[i] : 1;
            }
        } else {
            overflow_shape = sh;
            overflow_strides = st;
        }
    }

    int64_t* shape_ptr() noexcept {
        if (ndim == 0) return nullptr;
        return (ndim <= kInlineMaxDims) ? inline_shape : overflow_shape.data();
    }

    int64_t* strides_ptr() noexcept {
        if (ndim == 0) return nullptr;
        return (ndim <= kInlineMaxDims) ? inline_strides : overflow_strides.data();
    }
};

struct DLPackLegacyCombined {
    DLManagedTensor managed{};
    std::shared_ptr<BufferSlot> slot;
    DLPackShapeStorage dims;

    DLPackLegacyCombined(std::shared_ptr<BufferSlot> s,
                         const std::vector<int64_t>& sh,
                         const std::vector<int64_t>& st)
        : slot(std::move(s)) {
        dims.init(sh, st);
        if (slot) {
            slot->retain_dlpack();
        }
    }

    ~DLPackLegacyCombined() {
        if (slot) {
            slot->release_dlpack();
        }
    }
};

struct DLPackVersionedCombined {
    DLManagedTensorVersioned managed{};
    std::shared_ptr<BufferSlot> slot;
    DLPackShapeStorage dims;

    DLPackVersionedCombined(std::shared_ptr<BufferSlot> s,
                            const std::vector<int64_t>& sh,
                            const std::vector<int64_t>& st)
        : slot(std::move(s)) {
        dims.init(sh, st);
        if (slot) {
            slot->retain_dlpack();
        }
    }

    ~DLPackVersionedCombined() {
        if (slot) {
            slot->release_dlpack();
        }
    }
};

void dlpack_legacy_deleter(DLManagedTensor* self) noexcept {
    if (!self) return;
    auto* combined = static_cast<DLPackLegacyCombined*>(self->manager_ctx);
    delete combined;
}

void dlpack_versioned_deleter(DLManagedTensorVersioned* self) noexcept {
    if (!self) return;
    auto* combined = static_cast<DLPackVersionedCombined*>(self->manager_ctx);
    delete combined;
}

void legacy_capsule_destructor(PyObject* capsule) {
    // Only invoke deleter if consumer never claimed the capsule (name still "dltensor").
    if (PyCapsule_IsValid(capsule, kLegacyCapsuleName)) {
        auto* managed = static_cast<DLManagedTensor*>(
            PyCapsule_GetPointer(capsule, kLegacyCapsuleName));
        if (managed && managed->deleter) {
            managed->deleter(managed);
        }
    }
}

void versioned_capsule_destructor(PyObject* capsule) {
    // Only invoke deleter if consumer never claimed the capsule (name still "dltensor_versioned").
    if (PyCapsule_IsValid(capsule, kVersionedCapsuleName)) {
        auto* managed = static_cast<DLManagedTensorVersioned*>(
            PyCapsule_GetPointer(capsule, kVersionedCapsuleName));
        if (managed && managed->deleter) {
            managed->deleter(managed);
        }
    }
}

// ---------------------------------------------------------------------------
// Python Buffer Protocol Context (PEP 3118) — single allocation for ndim <= 8
// ---------------------------------------------------------------------------
struct BufferExportCtx {
    std::shared_ptr<BufferSlot> slot;
    size_t ndim = 0;
    Py_ssize_t inline_shape[kInlineMaxDims]{};
    Py_ssize_t inline_strides[kInlineMaxDims]{};
    std::vector<Py_ssize_t> overflow_shape;
    std::vector<Py_ssize_t> overflow_strides;  // In BYTES (PEP 3118 convention)

    BufferExportCtx(std::shared_ptr<BufferSlot> s,
                    const std::vector<int64_t>& sh,
                    const std::vector<int64_t>& st,
                    Py_ssize_t itemsize)
        : slot(std::move(s)), ndim(sh.size()) {
        if (ndim <= kInlineMaxDims) {
            for (size_t i = 0; i < ndim; ++i) {
                inline_shape[i] = static_cast<Py_ssize_t>(sh[i]);
                inline_strides[i] = static_cast<Py_ssize_t>(st[i]) * itemsize;
            }
        } else {
            overflow_shape.reserve(ndim);
            overflow_strides.reserve(ndim);
            for (size_t i = 0; i < ndim; ++i) {
                overflow_shape.push_back(static_cast<Py_ssize_t>(sh[i]));
                overflow_strides.push_back(static_cast<Py_ssize_t>(st[i]) * itemsize);
            }
        }
        if (slot) {
            slot->retain_dlpack();
        }
    }

    ~BufferExportCtx() {
        if (slot) {
            slot->release_dlpack();
        }
    }

    Py_ssize_t* shape_ptr() noexcept {
        if (ndim == 0) return nullptr;
        return (ndim <= kInlineMaxDims) ? inline_shape : overflow_shape.data();
    }

    Py_ssize_t* strides_ptr() noexcept {
        if (ndim == 0) return nullptr;
        return (ndim <= kInlineMaxDims) ? inline_strides : overflow_strides.data();
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// MetalTensor: Zero-Copy Dual-Device (kDLCPU / kDLMetal) Python Tensor Object
// ---------------------------------------------------------------------------
class MetalTensor {
public:
    MetalTensor(std::shared_ptr<BufferSlot> slot, TensorDesc desc) noexcept
        : slot_(std::move(slot)), desc_(std::move(desc)) {}

    const std::shared_ptr<BufferSlot>& slot() const noexcept { return slot_; }
    const TensorDesc& desc() const noexcept { return desc_; }

    nb::tuple shape_tuple() const {
        const Py_ssize_t n = static_cast<Py_ssize_t>(desc_.shape.size());
        PyObject* tup = PyTuple_New(n);
        if (!tup) throw nb::python_error();
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* v = PyLong_FromLongLong(desc_.shape[static_cast<size_t>(i)]);
            if (!v) {
                Py_DECREF(tup);
                throw nb::python_error();
            }
            PyTuple_SET_ITEM(tup, i, v);
        }
        return nb::steal<nb::tuple>(tup);
    }

    nb::tuple strides_tuple() const {
        const Py_ssize_t n = static_cast<Py_ssize_t>(desc_.strides.size());
        PyObject* tup = PyTuple_New(n);
        if (!tup) throw nb::python_error();
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* v = PyLong_FromLongLong(desc_.strides[static_cast<size_t>(i)]);
            if (!v) {
                Py_DECREF(tup);
                throw nb::python_error();
            }
            PyTuple_SET_ITEM(tup, i, v);
        }
        return nb::steal<nb::tuple>(tup);
    }

    DType dtype() const noexcept { return desc_.dtype; }
    PixelFormat format() const noexcept { return desc_.format; }
    Layout layout() const noexcept { return desc_.layout; }
    Device device() const noexcept { return desc_.device; }
    size_t nbytes() const noexcept { return desc_.nbytes; }
    size_t ndim() const noexcept { return desc_.shape.size(); }
    uint64_t byte_offset() const noexcept { return desc_.byte_offset; }
    int64_t numel() const noexcept { return desc_.numel(); }

    // Return a 0-copy view sharing the exact same BufferSlot with a different default DLPack device.
    MetalTensor with_device(Device dev) const {
        TensorDesc new_desc = desc_;
        new_desc.device = dev;
        return MetalTensor(slot_, std::move(new_desc));
    }

    // Return a 0-copy view slicing index `idx` along dimension 0 (e.g. Batch[i] -> Frame).
    MetalTensor slice_first_dim(int64_t idx) const {
        if (desc_.shape.size() < 2) {
            throw std::out_of_range("Cannot slice_first_dim on tensor with ndim < 2");
        }
        const int64_t dim0 = desc_.shape[0];
        int64_t norm_idx = idx < 0 ? (idx + dim0) : idx;
        if (norm_idx < 0 || norm_idx >= dim0) {
            throw std::out_of_range("slice_first_dim index out of range");
        }
        TensorDesc new_desc = desc_;
        const int64_t elem_offset = norm_idx * desc_.strides[0];
        new_desc.shape.assign(desc_.shape.begin() + 1, desc_.shape.end());
        new_desc.strides.assign(desc_.strides.begin() + 1, desc_.strides.end());
        new_desc.byte_offset =
            desc_.byte_offset + static_cast<uint64_t>(elem_offset) * dtype_size(desc_.dtype);
        new_desc.nbytes = static_cast<size_t>(new_desc.numel()) * dtype_size(desc_.dtype);
        return MetalTensor(slot_, std::move(new_desc));
    }

    // Return a view slicing [start:stop:step] along dimension 0 (0-copy when step == 1 or len <= 1).
    MetalTensor slice_first_dim_range(nb::slice slice) const {
        if (desc_.shape.size() < 2) {
            throw std::out_of_range("Cannot slice_first_dim_range on tensor with ndim < 2");
        }
        Py_ssize_t start = 0;
        Py_ssize_t stop = 0;
        Py_ssize_t step = 0;
        if (PySlice_Unpack(slice.ptr(), &start, &stop, &step) < 0) {
            throw nb::python_error();
        }
        const Py_ssize_t slicelength = PySlice_AdjustIndices(
            static_cast<Py_ssize_t>(desc_.shape[0]), &start, &stop, step);

        const size_t dt_sz = dtype_size(desc_.dtype);
        int64_t frame_elems = 1;
        for (size_t i = 1; i < desc_.shape.size(); ++i) {
            if (!checked_mul_i64(frame_elems, desc_.shape[i], frame_elems)) {
                throw std::overflow_error("slice_first_dim_range element count overflow");
            }
        }
        int64_t total_elems = 0;
        size_t total_bytes = 0;
        if (!checked_mul_i64(static_cast<int64_t>(slicelength), frame_elems, total_elems) ||
            !checked_mul_size(static_cast<size_t>(total_elems), dt_sz, total_bytes)) {
            throw std::overflow_error("slice_first_dim_range byte size overflow");
        }

        if (slicelength == 0) {
            TensorDesc new_desc = desc_;
            new_desc.shape[0] = 0;
            new_desc.nbytes = 0;
            return MetalTensor(slot_, std::move(new_desc));
        }

        if (step == 1 || slicelength == 1) {
            TensorDesc new_desc = desc_;
            const int64_t elem_offset = static_cast<int64_t>(start) * desc_.strides[0];
            new_desc.shape[0] = static_cast<int64_t>(slicelength);
            new_desc.byte_offset =
                desc_.byte_offset + static_cast<uint64_t>(elem_offset) * dt_sz;
            new_desc.nbytes = total_bytes;
            return MetalTensor(slot_, std::move(new_desc));
        }

        if (!slot_ || !slot_->cpu_data()) {
            throw std::runtime_error("MetalTensor holds no backing CPU pointer for strided slice");
        }
        size_t frame_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(frame_elems), dt_sz, frame_bytes)) {
            throw std::overflow_error("slice_first_dim_range frame byte size overflow");
        }

        std::shared_ptr<BufferSlot> dst_slot;
        {
            nb::gil_scoped_release release;
            dst_slot = DualGateBufferPool::shared().acquire(std::max<size_t>(total_bytes, 16u));
            if (!dst_slot || (total_bytes > 0 && !dst_slot->cpu_data())) {
                throw std::runtime_error("Failed to acquire BufferSlot for Batch slice");
            }
            const uint8_t* src_base =
                static_cast<const uint8_t*>(slot_->cpu_data()) + desc_.byte_offset;
            uint8_t* dst_base = static_cast<uint8_t*>(dst_slot->cpu_data());
            const int64_t src_stride_elems = desc_.strides[0];
            for (Py_ssize_t i = 0; i < slicelength; ++i) {
                const int64_t src_idx = static_cast<int64_t>(start) + static_cast<int64_t>(i) * static_cast<int64_t>(step);
                const size_t src_off = static_cast<size_t>(src_idx * src_stride_elems) * dt_sz;
                const size_t dst_off = static_cast<size_t>(i) * frame_bytes;
                if (frame_bytes > 0) {
                    std::memcpy(dst_base + dst_off, src_base + src_off, frame_bytes);
                }
            }
        }

        TensorDesc new_desc = desc_;
        new_desc.shape[0] = static_cast<int64_t>(slicelength);
        new_desc.strides[0] = frame_elems;
        new_desc.byte_offset = 0;
        new_desc.nbytes = total_bytes;
        return MetalTensor(std::move(dst_slot), std::move(new_desc));
    }

    std::pair<int32_t, int32_t> dlpack_device() const noexcept {
        return {to_dl_device_type(desc_.device), 0};
    }

    nb::object dlpack(nb::object stream = nb::none(),
                      nb::object max_version = nb::none(),
                      nb::object dl_device = nb::none(),
                      nb::object copy = nb::none()) const {
        // Stream parameter: MetalProcessor::wait_ticket has already completed GPU writes
        // before MetalTensor is constructed, so data is coherent across CPU & Metal streams.
        (void)stream;

        if (!slot_) {
            throw std::runtime_error("MetalTensor holds no backing BufferSlot");
        }

        // 1. Determine target DLPack device (honor explicit dl_device if provided).
        int32_t target_dev_type = to_dl_device_type(desc_.device);
        int32_t target_dev_id = 0;
        if (!dl_device.is_none()) {
            if (!nb::isinstance<nb::sequence>(dl_device) || nb::len(dl_device) != 2) {
                throw nb::buffer_error("dl_device must be a (device_type, device_id) 2-tuple");
            }
            nb::sequence seq = nb::cast<nb::sequence>(dl_device);
            target_dev_type = nb::cast<int32_t>(seq[0]);
            target_dev_id = nb::cast<int32_t>(seq[1]);
            if (target_dev_id != 0 ||
                (target_dev_type != kDLCPU && target_dev_type != kDLMetal)) {
                throw nb::buffer_error(
                    "metalcv only supports DLPack devices (kDLCPU=1, 0) and (kDLMetal=8, 0)");
            }
        }

        // 2. Determine protocol version (v1.0 DLManagedTensorVersioned vs legacy DLManagedTensor).
        bool use_versioned = false;
        if (!max_version.is_none()) {
            if (!nb::isinstance<nb::sequence>(max_version) || nb::len(max_version) != 2) {
                throw nb::value_error("max_version must be a (major, minor) 2-tuple or None");
            }
            nb::sequence ver_seq = nb::cast<nb::sequence>(max_version);
            int64_t req_major = nb::cast<int64_t>(ver_seq[0]);
            int64_t req_minor = nb::cast<int64_t>(ver_seq[1]);
            if (req_major < 0 || req_minor < 0) {
                throw nb::value_error("max_version components must be non-negative");
            }
            if (req_major >= 1) {
                use_versioned = true;
            }
        }

        // 3. Determine copy behavior (Apple Silicon UMA supports 0-copy for BOTH CPU & Metal!).
        bool do_copy = false;
        if (!copy.is_none()) {
            do_copy = nb::cast<bool>(copy);
        }

        std::shared_ptr<BufferSlot> export_slot = slot_;
        uint64_t export_byte_offset = desc_.byte_offset;
        uint64_t export_flags = 0;

        if (do_copy) {
            const size_t copy_bytes = desc_.nbytes;
            const size_t alloc_bytes = std::max<size_t>(copy_bytes, 16u);
            const void* src_cpu = slot_->cpu_data();
            if (copy_bytes > 0 && !src_cpu) {
                throw std::runtime_error("MetalTensor source cpu_data() is null");
            }
            {
                nb::gil_scoped_release release;
                export_slot = DualGateBufferPool::shared().acquire(alloc_bytes);
                if (!export_slot || (copy_bytes > 0 && !export_slot->cpu_data())) {
                    throw std::runtime_error("Failed to acquire BufferSlot for DLPack copy");
                }
                if (copy_bytes > 0) {
                    std::memcpy(export_slot->cpu_data(),
                                static_cast<const uint8_t*>(src_cpu) + desc_.byte_offset,
                                copy_bytes);
                }
            }
            export_byte_offset = 0;
            export_flags |= kDLPackFlagIsCopied;
        }

        // 4. CRITICAL Dual-Device Pointer Dispatch:
        //    - kDLCPU (1):   [mtlBuffer contents] CPU virtual address pointer
        //    - kDLMetal (8): (__bridge void*)id<MTLBuffer> Objective-C object pointer
        void* data_ptr = nullptr;
        if (target_dev_type == kDLCPU) {
            data_ptr = export_slot->cpu_data();
        } else {
            data_ptr = export_slot->mtl_buffer_handle();
        }
        if (!data_ptr && desc_.nbytes > 0) {
            throw std::runtime_error("Backing BufferSlot returned null pointer for requested device");
        }

        // 5. Build single-allocation combined DLPack struct and DLTensor.
        auto populate_dl_tensor = [&](DLTensor& t, DLPackShapeStorage& dims) {
            t.data = data_ptr;
            t.device = DLDevice{target_dev_type, target_dev_id};
            t.ndim = static_cast<int32_t>(dims.ndim);
            t.dtype = to_dl_dtype(desc_.dtype);
            t.shape = dims.shape_ptr();
            t.strides = dims.strides_ptr();
            t.byte_offset = export_byte_offset;
        };

        if (use_versioned) {
            auto* combined = new DLPackVersionedCombined(
                std::move(export_slot), desc_.shape, desc_.strides);
            combined->managed.version = DLPackVersion{1, 0};
            combined->managed.manager_ctx = combined;
            combined->managed.deleter = dlpack_versioned_deleter;
            combined->managed.flags = export_flags;
            populate_dl_tensor(combined->managed.dl_tensor, combined->dims);

            PyObject* cap = PyCapsule_New(
                &combined->managed, kVersionedCapsuleName, versioned_capsule_destructor);
            if (!cap) {
                combined->managed.deleter(&combined->managed);
                throw nb::python_error();
            }
            return nb::steal<nb::object>(cap);
        } else {
            auto* combined = new DLPackLegacyCombined(
                std::move(export_slot), desc_.shape, desc_.strides);
            populate_dl_tensor(combined->managed.dl_tensor, combined->dims);
            combined->managed.manager_ctx = combined;
            combined->managed.deleter = dlpack_legacy_deleter;

            PyObject* cap = PyCapsule_New(
                &combined->managed, kLegacyCapsuleName, legacy_capsule_destructor);
            if (!cap) {
                combined->managed.deleter(&combined->managed);
                throw nb::python_error();
            }
            return nb::steal<nb::object>(cap);
        }
    }

    // -----------------------------------------------------------------------
    // Debug / Zero-Copy Verification Introspection Helpers
    // -----------------------------------------------------------------------
    uintptr_t debug_cpu_ptr() const noexcept {
        if (!slot_ || !slot_->cpu_data()) return 0;
        return reinterpret_cast<uintptr_t>(slot_->cpu_data()) +
               static_cast<uintptr_t>(desc_.byte_offset);
    }

    uintptr_t debug_mtl_buffer_ptr() const noexcept {
        if (!slot_) return 0;
        return reinterpret_cast<uintptr_t>(slot_->mtl_buffer_handle());
    }

    int64_t debug_metal_retain_count() const noexcept {
        return slot_ ? slot_->metal_retain_count() : 0;
    }

    int64_t debug_dlpack_refcount() const noexcept {
        return slot_ ? slot_->dlpack_refcount() : 0;
    }

    uint64_t debug_slot_id() const noexcept {
        return slot_ ? slot_->slot_id() : 0;
    }

    long debug_use_count() const noexcept {
        return slot_.use_count();
    }

    std::string repr() const {
        std::ostringstream oss;
        oss << "MetalTensor(shape=(";
        for (size_t i = 0; i < desc_.shape.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << desc_.shape[i];
        }
        if (desc_.shape.size() == 1) oss << ",";
        oss << "), dtype=" << dtype_name(desc_.dtype)
            << ", format=" << pixel_format_name(desc_.format)
            << ", layout=" << layout_name(desc_.layout)
            << ", device=" << (desc_.device == Device::CPU ? "CPU" : "METAL")
            << ", slot_id=" << debug_slot_id() << ")";
        return oss.str();
    }

private:
    std::shared_ptr<BufferSlot> slot_;
    TensorDesc desc_;
};

// ---------------------------------------------------------------------------
// Python Buffer Protocol Slot Implementations (Py_bf_getbuffer / releasebuffer)
// ---------------------------------------------------------------------------
namespace {

int metal_tensor_getbuffer(PyObject* exporter, Py_buffer* view, int flags) {
    if (!exporter || !view) {
        PyErr_SetString(PyExc_SystemError, "Invalid buffer protocol arguments");
        return -1;
    }

    if (!nb::inst_ready(exporter)) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor instance is not initialized");
        return -1;
    }

    MetalTensor* self = nb::inst_ptr<MetalTensor>(exporter);
    if (!self || !self->slot()) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor holds no backing buffer");
        return -1;
    }

    const TensorDesc& desc = self->desc();
    const auto& slot = self->slot();

    if (desc.nbytes > 0 && !slot->cpu_data()) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor cpu_data() is null");
        return -1;
    }

    const bool c_contig = is_c_contiguous(desc.shape, desc.strides);
    const bool f_contig = is_f_contiguous(desc.shape, desc.strides);

    if ((flags & PyBUF_C_CONTIGUOUS) == PyBUF_C_CONTIGUOUS && !c_contig) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor is not C-contiguous");
        return -1;
    }
    if ((flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS && !f_contig) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor is not F-contiguous");
        return -1;
    }
    if ((flags & PyBUF_ANY_CONTIGUOUS) == PyBUF_ANY_CONTIGUOUS && !c_contig && !f_contig) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor is not contiguous");
        return -1;
    }
    if (!(flags & PyBUF_STRIDES) && !c_contig) {
        PyErr_SetString(PyExc_BufferError, "MetalTensor requires strided buffer access");
        return -1;
    }

    const Py_ssize_t itemsize = static_cast<Py_ssize_t>(dtype_size(desc.dtype));
    const char* fmt = to_pep3118_format(desc.dtype);

    BufferExportCtx* ctx = nullptr;
    try {
        ctx = new BufferExportCtx(slot, desc.shape, desc.strides, itemsize);
    } catch (const std::exception& e) {
        delete ctx;
        PyErr_SetString(PyExc_MemoryError, e.what());
        return -1;
    }

    void* base_ptr = slot->cpu_data();
    view->buf = base_ptr
        ? static_cast<void*>(static_cast<uint8_t*>(base_ptr) + desc.byte_offset)
        : nullptr;
    view->obj = exporter;
    Py_INCREF(exporter);
    view->len = static_cast<Py_ssize_t>(desc.nbytes);
    view->readonly = 0;
    view->suboffsets = nullptr;
    view->internal = ctx;

    if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
        view->format = const_cast<char*>(fmt);
        view->itemsize = itemsize;
    } else {
        view->format = nullptr;
        view->itemsize = (flags & PyBUF_ND) ? itemsize : 1;
    }

    if ((flags & PyBUF_ND) == PyBUF_ND) {
        view->ndim = static_cast<int>(ctx->ndim);
        view->shape = ctx->shape_ptr();
        if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) {
            view->strides = ctx->strides_ptr();
        } else {
            view->strides = nullptr;
        }
    } else {
        view->ndim = 1;
        view->shape = nullptr;
        view->strides = nullptr;
    }

    return 0;
}

void metal_tensor_releasebuffer(PyObject* /*exporter*/, Py_buffer* view) {
    if (!view) return;
    auto* ctx = static_cast<BufferExportCtx*>(view->internal);
    delete ctx;
    view->internal = nullptr;
    // Note: CPython's PyBuffer_Release automatically calls Py_DECREF(view->obj).
}

PyType_Slot kMetalTensorTypeSlots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(metal_tensor_getbuffer)},
    {Py_bf_releasebuffer, reinterpret_cast<void*>(metal_tensor_releasebuffer)},
    {0, nullptr},
};

}  // namespace

// ---------------------------------------------------------------------------
// Public Registration & Factory (called from src/bindings/module.mm)
// ---------------------------------------------------------------------------
nb::object make_metal_tensor(std::shared_ptr<BufferSlot> slot, TensorDesc desc) {
    return nb::cast(MetalTensor(std::move(slot), std::move(desc)));
}

void bind_metal_tensor(nb::module_& m) {
    nb::class_<MetalTensor>(
        m,
        "MetalTensor",
        nb::type_slots(kMetalTensorTypeSlots),
        "Zero-copy Apple Silicon UMA tensor supporting DLPack v1.0 (kDLCPU & kDLMetal) "
        "and the Python Buffer Protocol.")
        .def_prop_ro("shape", &MetalTensor::shape_tuple, "Tensor shape tuple.")
        .def_prop_ro("strides", &MetalTensor::strides_tuple, "Tensor element strides tuple.")
        .def_prop_ro("dtype", &MetalTensor::dtype, "Tensor element dtype.")
        .def_prop_ro("format", &MetalTensor::format, "Pixel format (RGB, BGR, RGBA).")
        .def_prop_ro("layout", &MetalTensor::layout, "Memory layout (HWC or NCHW).")
        .def_prop_ro("device", &MetalTensor::device, "Default DLPack export device (CPU or METAL).")
        .def_prop_ro("nbytes", &MetalTensor::nbytes, "Total tensor size in bytes.")
        .def_prop_ro("ndim", &MetalTensor::ndim, "Number of tensor dimensions.")
        .def_prop_ro("byte_offset", &MetalTensor::byte_offset, "Byte offset inside backing MTLBuffer.")
        .def_prop_ro("numel", &MetalTensor::numel, "Total number of elements.")
        .def("with_device",
             &MetalTensor::with_device,
             nb::arg("device"),
             "Return a 0-copy MetalTensor view sharing the same BufferSlot with a different default DLPack device.")
        .def("slice_first_dim",
             &MetalTensor::slice_first_dim,
             nb::arg("index"),
             "Return a 0-copy MetalTensor view slicing along dimension 0 (supports negative indices).")
        .def("slice_first_dim_range",
             &MetalTensor::slice_first_dim_range,
             nb::arg("slice"),
             "Return a MetalTensor slicing [start:stop:step] along dimension 0 (0-copy for step=1 or len<=1).")
        .def("__dlpack__",
             &MetalTensor::dlpack,
             nb::arg("stream") = nb::none(),
             nb::arg("max_version") = nb::none(),
             nb::arg("dl_device") = nb::none(),
             nb::arg("copy") = nb::none(),
             "Export zero-copy DLPack capsule (v1.0 dltensor_versioned or legacy dltensor) "
             "with dual-device pointer dispatch (kDLCPU -> cpu contents, kDLMetal -> id<MTLBuffer>).")
        .def("__dlpack_device__",
             &MetalTensor::dlpack_device,
             "Return default DLPack (device_type, device_id) tuple.")
        .def("_debug_cpu_ptr",
             &MetalTensor::debug_cpu_ptr,
             "Return integer CPU virtual address ([mtlBuffer contents] + byte_offset).")
        .def("_debug_mtl_buffer_ptr",
             &MetalTensor::debug_mtl_buffer_ptr,
             "Return integer bridged id<MTLBuffer> object pointer.")
        .def("_debug_metal_retain_count",
             &MetalTensor::debug_metal_retain_count,
             "Return CFGetRetainCount on the underlying id<MTLBuffer>.")
        .def("_debug_dlpack_refcount",
             &MetalTensor::debug_dlpack_refcount,
             "Return active DLPack / BufferProtocol refcount on the backing BufferSlot.")
        .def("_debug_slot_id",
             &MetalTensor::debug_slot_id,
             "Return unique DualGateBufferPool slot ID.")
        .def("_debug_use_count",
             &MetalTensor::debug_use_count,
             "Return C++ std::shared_ptr<BufferSlot> use_count.")
        .def("__repr__", &MetalTensor::repr);
}

}  // namespace bindings
}  // namespace metalcv
