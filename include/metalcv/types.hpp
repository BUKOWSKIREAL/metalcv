#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace metalcv {

inline constexpr int32_t kMaxOutputDimension = 32768;

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
    return !__builtin_mul_overflow(a, b, &out);
}

enum class PixelFormat : uint8_t {
    RGB = 0,
    BGR = 1,
    RGBA = 2,
};

enum class DType : uint8_t {
    UINT8 = 0,
    FLOAT16 = 1,
    FLOAT32 = 2,
};

// Layout convention:
// - HWC:  single frame shape (H, W, C), batch shape (B, H, W, C)
// - NCHW: single frame shape (C, H, W), batch shape (B, C, H, W)
enum class Layout : uint8_t {
    HWC = 0,
    NCHW = 1,
};

enum class ColorSpace : uint8_t {
    SRGB = 0,
    BT2020_HDR = 1,
};

enum class ResizeMode : uint8_t {
    AUTO_ANTIALIAS = 0,
    BILINEAR = 1,
};

enum class Device : uint8_t {
    CPU = 0,
    METAL = 1,
};

constexpr uint32_t channel_count(PixelFormat fmt) noexcept {
    return fmt == PixelFormat::RGBA ? 4u : 3u;
}

constexpr size_t dtype_size(DType dt) noexcept {
    switch (dt) {
        case DType::UINT8:
            return 1u;
        case DType::FLOAT16:
            return 2u;
        case DType::FLOAT32:
            return 4u;
    }
    return 1u;
}

constexpr const char* pixel_format_name(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB:
            return "RGB";
        case PixelFormat::BGR:
            return "BGR";
        case PixelFormat::RGBA:
            return "RGBA";
    }
    return "RGB";
}

constexpr const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::UINT8:
            return "uint8";
        case DType::FLOAT16:
            return "float16";
        case DType::FLOAT32:
            return "float32";
    }
    return "uint8";
}

constexpr const char* layout_name(Layout layout) noexcept {
    switch (layout) {
        case Layout::HWC:
            return "HWC";
        case Layout::NCHW:
            return "NCHW";
    }
    return "HWC";
}

// Normalization parameters are always defined in RGB channel order (R, G, B).
// BGR swizzle occurs after normalization in the Metal shader.
struct NormalizeParams {
    std::array<float, 3> mean{0.0f, 0.0f, 0.0f};
    std::array<float, 3> std{1.0f, 1.0f, 1.0f};
    bool enabled = false;
};

inline constexpr bool is_valid_rotation_setting(int32_t rot) noexcept {
    return rot == -1 || rot == 0 || rot == 90 || rot == 180 || rot == 270;
}

constexpr int32_t normalize_rotation_deg(int32_t deg) noexcept {
    int32_t m = ((deg % 360) + 360) % 360;
    int32_t q = ((m + 45) / 90) % 4;
    return q * 90;
}

struct PreprocessConfig {
    // 0 means native dimension (if only one of width/height is > 0, the other preserves aspect ratio).
    int32_t width = 0;
    int32_t height = 0;
    PixelFormat format = PixelFormat::RGB;
    DType dtype = DType::UINT8;
    Layout layout = Layout::HWC;
    ColorSpace color_space = ColorSpace::SRGB;
    ResizeMode resize_mode = ResizeMode::AUTO_ANTIALIAS;
    NormalizeParams normalize{};
    // Automatically apply track preferredTransform rotation (default: true, matches cv2.VideoCapture).
    bool auto_rotate = true;
    // Effective clockwise rotation in degrees: -1 = auto from track when auto_rotate is true,
    // or explicit override in {0, 90, 180, 270}.
    int32_t rotation = -1;

    constexpr int32_t effective_rotation(int32_t track_rotation) const noexcept {
        if (rotation >= 0) {
            return normalize_rotation_deg(rotation);
        }
        return auto_rotate ? normalize_rotation_deg(track_rotation) : 0;
    }

    void resolve_dimensions(int32_t src_w, int32_t src_h, int32_t& out_w, int32_t& out_h) const noexcept {
        if (src_w <= 0) src_w = 1;
        if (src_h <= 0) src_h = 1;
        constexpr double kMaxI32 = static_cast<double>(std::numeric_limits<int32_t>::max());
        if (width <= 0 && height <= 0) {
            out_w = src_w;
            out_h = src_h;
        } else if (width > 0 && height <= 0) {
            out_w = width;
            const double scaled = std::llround(static_cast<double>(src_h) * width / src_w);
            out_h = static_cast<int32_t>(std::clamp(scaled, 1.0, kMaxI32));
        } else if (width <= 0 && height > 0) {
            out_h = height;
            const double scaled = std::llround(static_cast<double>(src_w) * height / src_h);
            out_w = static_cast<int32_t>(std::clamp(scaled, 1.0, kMaxI32));
        } else {
            out_w = width;
            out_h = height;
        }
    }

    bool try_frame_elements(int32_t out_w, int32_t out_h, size_t& out) const noexcept {
        if (out_w <= 0 || out_h <= 0) {
            out = 0;
            return false;
        }
        size_t hw = 0;
        if (!checked_mul_size(static_cast<size_t>(out_w), static_cast<size_t>(out_h), hw)) {
            return false;
        }
        return checked_mul_size(hw, static_cast<size_t>(channel_count(format)), out);
    }

    bool try_frame_bytes(int32_t out_w, int32_t out_h, size_t& out) const noexcept {
        size_t elems = 0;
        if (!try_frame_elements(out_w, out_h, elems)) {
            return false;
        }
        return checked_mul_size(elems, dtype_size(dtype), out);
    }

    bool try_batch_bytes(size_t batch_size, int32_t out_w, int32_t out_h, size_t& out) const noexcept {
        if (batch_size == 0) {
            out = 0;
            return true;
        }
        size_t fb = 0;
        if (!try_frame_bytes(out_w, out_h, fb)) {
            return false;
        }
        return checked_mul_size(batch_size, fb, out);
    }

    size_t frame_elements(int32_t out_w, int32_t out_h) const noexcept {
        size_t out = 0;
        if (!try_frame_elements(out_w, out_h, out)) {
            return 0;
        }
        return out;
    }

    size_t frame_bytes(int32_t out_w, int32_t out_h) const noexcept {
        size_t out = 0;
        if (!try_frame_bytes(out_w, out_h, out)) {
            return 0;
        }
        return out;
    }
};

inline bool validate_preprocess_config(const PreprocessConfig& cfg,
                                       std::string* out_error = nullptr) noexcept {
    auto fail = [&](const char* msg) noexcept -> bool {
        if (out_error != nullptr) {
            *out_error = msg;
        }
        return false;
    };

    if (cfg.width < 0 || cfg.height < 0) {
        return fail("PreprocessConfig width and height must be non-negative");
    }
    if (cfg.width > kMaxOutputDimension || cfg.height > kMaxOutputDimension) {
        return fail("PreprocessConfig width/height exceeds maximum supported dimension (32768)");
    }
    if (!is_valid_rotation_setting(cfg.rotation)) {
        return fail("PreprocessConfig rotation must be -1 (auto) or one of {0, 90, 180, 270}");
    }
    for (float m : cfg.normalize.mean) {
        if (!std::isfinite(m)) {
            return fail("NormalizeParams mean elements must be finite");
        }
    }
    for (float s : cfg.normalize.std) {
        if (!std::isfinite(s) || !(s > 0.0f)) {
            return fail("NormalizeParams std elements must be finite and strictly positive");
        }
    }
    if (cfg.normalize.enabled && cfg.dtype == DType::UINT8) {
        return fail("Normalization is not supported with DType::UINT8; use FLOAT16 or FLOAT32");
    }
    return true;
}

inline void require_valid_preprocess_config(const PreprocessConfig& cfg) {
    std::string err;
    if (!validate_preprocess_config(cfg, &err)) {
        throw std::invalid_argument(err);
    }
}

struct VideoInfo {
    int32_t width = 0;
    int32_t height = 0;
    double fps = 0.0;
    int64_t frame_count = 0;
    double duration_sec = 0.0;
    std::string codec;
    bool is_10bit = false;
    bool is_hdr = false;
    bool is_hdr_10bit = false;
    bool has_hardware_decode = false;
    // Clockwise display rotation in degrees from AVAssetTrack.preferredTransform (0, 90, 180, 270).
    int32_t rotation = 0;
};

struct CodecSupport {
    bool h264 = false;
    bool hevc = false;
    bool av1 = false;
    bool vp9 = false;
};

struct PoolStats {
    size_t total_slots = 0;
    size_t active_slots = 0;
    uint64_t reclaimed_count = 0;
    uint64_t allocated_count = 0;
    size_t total_bytes = 0;
    size_t idle_bytes = 0;
};

struct TensorDesc {
    std::vector<int64_t> shape;
    // Strides in elements (matching DLPack DLTensor.strides convention).
    std::vector<int64_t> strides;
    DType dtype = DType::UINT8;
    PixelFormat format = PixelFormat::RGB;
    Layout layout = Layout::HWC;
    uint64_t byte_offset = 0;
    size_t nbytes = 0;
    Device device = Device::METAL;

    int64_t numel() const noexcept {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (int64_t dim : shape) {
            n *= dim;
        }
        return n;
    }

    static TensorDesc make_frame(int32_t height,
                                 int32_t width,
                                 PixelFormat fmt,
                                 DType dt,
                                 Layout lay,
                                 Device dev = Device::METAL) {
        TensorDesc desc;
        const int64_t h = std::max<int32_t>(0, height);
        const int64_t w = std::max<int32_t>(0, width);
        const int64_t c = static_cast<int64_t>(channel_count(fmt));
        int64_t wc = 0;
        int64_t hw = 0;
        int64_t hwc = 0;
        size_t nbytes = 0;
        if (!checked_mul_i64(w, c, wc) ||
            !checked_mul_i64(h, w, hw) ||
            !checked_mul_i64(hw, c, hwc) ||
            !checked_mul_size(static_cast<size_t>(hwc), dtype_size(dt), nbytes)) {
            throw std::overflow_error("TensorDesc::make_frame size overflow");
        }
        desc.dtype = dt;
        desc.format = fmt;
        desc.layout = lay;
        desc.device = dev;
        desc.byte_offset = 0;
        if (lay == Layout::HWC) {
            desc.shape = {h, w, c};
            desc.strides = {wc, c, 1};
        } else {
            desc.shape = {c, h, w};
            desc.strides = {hw, w, 1};
        }
        desc.nbytes = nbytes;
        return desc;
    }

    static TensorDesc make_batch(int64_t batch_size,
                                 int32_t height,
                                 int32_t width,
                                 PixelFormat fmt,
                                 DType dt,
                                 Layout lay,
                                 Device dev = Device::METAL) {
        TensorDesc desc;
        const int64_t b = std::max<int64_t>(0, batch_size);
        const int64_t h = std::max<int32_t>(0, height);
        const int64_t w = std::max<int32_t>(0, width);
        const int64_t c = static_cast<int64_t>(channel_count(fmt));
        int64_t wc = 0;
        int64_t hw = 0;
        int64_t hwc = 0;
        int64_t bhwc = 0;
        size_t nbytes = 0;
        if (!checked_mul_i64(w, c, wc) ||
            !checked_mul_i64(h, w, hw) ||
            !checked_mul_i64(hw, c, hwc) ||
            !checked_mul_i64(b, hwc, bhwc) ||
            !checked_mul_size(static_cast<size_t>(bhwc), dtype_size(dt), nbytes)) {
            throw std::overflow_error("TensorDesc::make_batch size overflow");
        }
        desc.dtype = dt;
        desc.format = fmt;
        desc.layout = lay;
        desc.device = dev;
        desc.byte_offset = 0;
        if (lay == Layout::HWC) {
            desc.shape = {b, h, w, c};
            desc.strides = {hwc, wc, c, 1};
        } else {
            desc.shape = {b, c, h, w};
            desc.strides = {hwc, hw, w, 1};
        }
        desc.nbytes = nbytes;
        return desc;
    }
};

}  // namespace metalcv
