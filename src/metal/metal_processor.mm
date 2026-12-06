#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metalcv/metal_processor.hpp"
#include "metalcv_metallib.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace metalcv {

namespace {

// Must match PreprocessUniforms in src/shaders/fused_preprocess.metal byte-for-byte.
struct alignas(16) PreprocessUniforms {
    uint64_t dst_elem_offset;

    uint32_t dst_width;
    uint32_t dst_height;
    uint32_t aa_taps_x;
    uint32_t aa_taps_y;

    uint32_t pixel_format;
    uint32_t layout;
    uint32_t transfer_mode;
    uint32_t normalize_enabled;

    uint32_t c_aa_taps_x;
    uint32_t c_aa_taps_y;

    float y_uv_rect[4];
    float y_uv_clamp[4];
    float c_uv_rect[4];
    float c_uv_clamp[4];

    float inv_params[4];

    float ycbcr_row0[4];
    float ycbcr_row1[4];
    float ycbcr_row2[4];

    float gamut_row0[4];
    float gamut_row1[4];
    float gamut_row2[4];

    float norm_mean[4];
    float norm_inv_std[4];
};

static_assert(sizeof(PreprocessUniforms) == 256,
              "PreprocessUniforms layout must be exactly 256 bytes to match MSL shader");

constexpr uint32_t kTransferNone = 0u;
constexpr uint32_t kTransferHLGToSRGB = 1u;
constexpr uint32_t kTransferPQToSRGB = 2u;
constexpr uint32_t kTransferSDRGamutToSRGB = 3u;

constexpr size_t kTicketRingSize = 512u;
constexpr uint64_t kTicketRingMask = kTicketRingSize - 1u;

struct Mat3 {
    float r0[4];
    float r1[4];
    float r2[4];
};

// ITU-R YCbCr -> R'G'B' matrices (exact derivations from Kr, Kb)
constexpr Mat3 kYCbCrBT601 = {
    { 1.0f,  0.00000000f,  1.40200000f, 0.0f },
    { 1.0f, -0.34413629f, -0.71413629f, 0.0f },
    { 1.0f,  1.77200000f,  0.00000000f, 0.0f },
};

constexpr Mat3 kYCbCrBT709 = {
    { 1.0f,  0.00000000f,  1.57480000f, 0.0f },
    { 1.0f, -0.18732427f, -0.46812427f, 0.0f },
    { 1.0f,  1.85560000f,  0.00000000f, 0.0f },
};

constexpr Mat3 kYCbCrBT2020 = {
    { 1.0f,  0.00000000f,  1.47460000f, 0.0f },
    { 1.0f, -0.16455313f, -0.57135313f, 0.0f },
    { 1.0f,  1.88140000f,  0.00000000f, 0.0f },
};

constexpr Mat3 kYCbCrSMPTE240M = {
    { 1.0f,  0.00000000f,  1.57600000f, 0.0f },
    { 1.0f, -0.22663623f, -0.47663623f, 0.0f },
    { 1.0f,  1.82600000f,  0.00000000f, 0.0f },
};

// Linear RGB gamut mapping matrices (CIE D65)
constexpr Mat3 kGamutIdentity = {
    { 1.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 1.0f, 0.0f, 0.0f },
    { 0.0f, 0.0f, 1.0f, 0.0f },
};

// ITU-R BT.2020 -> BT.709 / sRGB linear 3x3 matrix (ITU-R BT.2087)
constexpr Mat3 kGamutBT2020ToBT709 = {
    {  1.6604910f, -0.5876411f, -0.0728499f, 0.0f },
    { -0.1245505f,  1.1328999f, -0.0083494f, 0.0f },
    { -0.0181508f, -0.1005789f,  1.1187297f, 0.0f },
};

// Display P3 (D65) -> BT.709 / sRGB linear 3x3 matrix
constexpr Mat3 kGamutP3ToBT709 = {
    {  1.2249401f, -0.2249401f,  0.0000000f, 0.0f },
    { -0.0420569f,  1.0420569f,  0.0000000f, 0.0f },
    { -0.0196376f, -0.0786361f,  1.0982737f, 0.0f },
};

inline void copy_mat3(const Mat3& src, float r0[4], float r1[4], float r2[4]) noexcept {
    std::memcpy(r0, src.r0, sizeof(float) * 4);
    std::memcpy(r1, src.r1, sizeof(float) * 4);
    std::memcpy(r2, src.r2, sizeof(float) * 4);
}

// Fold YCbCr range unpacking (y_off, y_scale, c_off, c_scale) directly into the 3x3 matrix + bias (.w)
inline void fold_ycbcr_matrix(const Mat3& m,
                              float y_off,
                              float y_scale,
                              float c_off,
                              float c_scale,
                              float r0[4],
                              float r1[4],
                              float r2[4]) noexcept {
    auto fold_row = [&](const float src[4], float dst[4]) {
        const float a0 = src[0] * y_scale;
        const float a1 = src[1] * c_scale;
        const float a2 = src[2] * c_scale;
        dst[0] = a0;
        dst[1] = a1;
        dst[2] = a2;
        dst[3] = -(a0 * y_off + (a1 + a2) * c_off);
    };
    fold_row(m.r0, r0);
    fold_row(m.r1, r1);
    fold_row(m.r2, r2);
}

inline uint32_t dtype_index(DType dt) noexcept {
    switch (dt) {
        case DType::UINT8:
            return 0u;
        case DType::FLOAT16:
            return 1u;
        case DType::FLOAT32:
            return 2u;
    }
    return 0u;
}

// Compact bit-packed key for specialized compute pipeline lookup (25 bits).
inline uint32_t make_pso_key(bool is_bgra,
                             bool is_vec4,
                             uint32_t dt_idx,
                             bool has_transfer,
                             bool layout_nchw,
                             uint32_t pixel_format,
                             bool normalize,
                             uint32_t aa_x,
                             uint32_t aa_y,
                             uint32_t c_aa_x,
                             uint32_t c_aa_y,
                             uint32_t rot_code) noexcept {
    return (is_bgra ? 1u : 0u) |
           ((is_vec4 ? 1u : 0u) << 1) |
           ((dt_idx & 3u) << 2) |
           ((has_transfer ? 1u : 0u) << 4) |
           ((layout_nchw ? 1u : 0u) << 5) |
           ((pixel_format & 3u) << 6) |
           ((normalize ? 1u : 0u) << 8) |
           ((aa_x & 15u) << 9) |
           ((aa_y & 15u) << 13) |
           ((c_aa_x & 7u) << 17) |
           ((c_aa_y & 7u) << 20) |
           ((rot_code & 3u) << 23);
}

inline NSString* kernel_name_for(bool is_bgra, bool is_vec4, uint32_t dt_idx) noexcept {
    if (is_bgra) {
        switch (dt_idx) {
            case 0u: return @"fused_preprocess_bgra_u8";
            case 1u: return @"fused_preprocess_bgra_f16";
            default: return @"fused_preprocess_bgra_f32";
        }
    }
    if (is_vec4) {
        switch (dt_idx) {
            case 0u: return @"fused_preprocess_yuv_u8_vec4";
            case 1u: return @"fused_preprocess_yuv_f16_vec4";
            default: return @"fused_preprocess_yuv_f32_vec4";
        }
    }
    switch (dt_idx) {
        case 0u: return @"fused_preprocess_yuv_u8";
        case 1u: return @"fused_preprocess_yuv_f16";
        default: return @"fused_preprocess_yuv_f32";
    }
}

inline id<MTLComputePipelineState> compile_specialized_pso(id<MTLDevice> device,
                                                           id<MTLLibrary> library,
                                                           bool is_bgra,
                                                           bool is_vec4,
                                                           uint32_t dt_idx,
                                                           bool has_transfer,
                                                           bool layout_nchw,
                                                           uint32_t pixel_format,
                                                           bool normalize,
                                                           uint32_t aa_x,
                                                           uint32_t aa_y,
                                                           uint32_t c_aa_x,
                                                           uint32_t c_aa_y,
                                                           uint32_t rot_code) {
    @autoreleasepool {
        MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
        bool b_transfer = has_transfer;
        bool b_nchw = layout_nchw;
        uint32_t u_fmt = pixel_format;
        bool b_norm = normalize;
        uint32_t u_aax = aa_x;
        uint32_t u_aay = aa_y;
        uint32_t u_caax = c_aa_x;
        uint32_t u_caay = c_aa_y;
        uint32_t u_rot = rot_code & 3u;

        [constants setConstantValue:&b_transfer type:MTLDataTypeBool atIndex:0];
        [constants setConstantValue:&b_nchw type:MTLDataTypeBool atIndex:1];
        [constants setConstantValue:&u_fmt type:MTLDataTypeUInt atIndex:2];
        [constants setConstantValue:&b_norm type:MTLDataTypeBool atIndex:3];
        if (!is_vec4) {
            [constants setConstantValue:&u_aax type:MTLDataTypeUInt atIndex:4];
            [constants setConstantValue:&u_aay type:MTLDataTypeUInt atIndex:5];
            if (!is_bgra) {
                [constants setConstantValue:&u_caax type:MTLDataTypeUInt atIndex:6];
                [constants setConstantValue:&u_caay type:MTLDataTypeUInt atIndex:7];
            }
            [constants setConstantValue:&u_rot type:MTLDataTypeUInt atIndex:8];
        }

        NSString* fnName = kernel_name_for(is_bgra, is_vec4, dt_idx);
        NSError* fnErr = nil;
        id<MTLFunction> fn = [library newFunctionWithName:fnName
                                           constantValues:constants
                                                    error:&fnErr];
        if (fn == nil || fnErr != nil) {
            return nil;
        }
        NSError* psoErr = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn
                                                                                error:&psoErr];
        if (pso == nil || psoErr != nil) {
            return nil;
        }
        return pso;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// MetalProcessor::Impl
// -----------------------------------------------------------------------------

struct MetalProcessor::Impl {
    std::mutex init_mutex;
    std::atomic<bool> initialized{false};

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> command_queue = nil;
    id<MTLLibrary> library = nil;

    // Specialized PSO cache (keyed by bit-packed config; read-mostly, tiny map).
    std::mutex pso_mutex;
    std::unordered_map<uint32_t, id<MTLComputePipelineState>> pso_cache;

    std::mutex cache_mutex;
    CVMetalTextureCacheRef texture_cache = nullptr;
    uint64_t enqueue_count = 0;

    // Lock-free completion ticket ring (zero per-frame heap alloc, zero mutex on fast path).
    std::atomic<uint64_t> next_ticket{0};
    std::atomic<uint64_t> in_flight_count{0};
    std::atomic<uint32_t> active_waiters{0};
    std::array<std::atomic<uint64_t>, kTicketRingSize> completed_ring;
    std::mutex wait_mutex;
    std::condition_variable wait_cv;

    // Asynchronous GPU error tracking (populated only when a command buffer fails).
    std::atomic<uint64_t> error_count{0};
    std::mutex error_mutex;
    std::unordered_map<uint64_t, std::string> failed_tickets;
    std::atomic<int32_t> inject_error_count{0};
    std::string inject_error_msg = "Injected Metal command buffer error";

    void record_ticket_error(uint64_t ticket, std::string msg) {
        std::lock_guard<std::mutex> lk(error_mutex);
        if (failed_tickets.size() >= 256u) {
            auto oldest = failed_tickets.begin();
            for (auto it = failed_tickets.begin(); it != failed_tickets.end(); ++it) {
                if (it->first < oldest->first) {
                    oldest = it;
                }
            }
            if (oldest != failed_tickets.end()) {
                failed_tickets.erase(oldest);
                if (error_count.load(std::memory_order_relaxed) > 0) {
                    error_count.fetch_sub(1, std::memory_order_release);
                }
            }
        }
        auto [it, inserted] = failed_tickets.emplace(ticket, std::move(msg));
        if (inserted) {
            error_count.fetch_add(1, std::memory_order_release);
        } else {
            it->second = std::move(msg);
        }
    }

    Impl() {
        for (auto& slot : completed_ring) {
            slot.store(0, std::memory_order_relaxed);
        }
    }

    id<MTLComputePipelineState> get_or_compile_pso(bool is_bgra,
                                                   bool is_vec4,
                                                   uint32_t dt_idx,
                                                   bool has_transfer,
                                                   bool layout_nchw,
                                                   uint32_t pixel_format,
                                                   bool normalize,
                                                   uint32_t aa_x,
                                                   uint32_t aa_y,
                                                   uint32_t c_aa_x,
                                                   uint32_t c_aa_y,
                                                   uint32_t rot_code,
                                                   bool& out_cached) {
        out_cached = true;
        const uint32_t key = make_pso_key(
            is_bgra, is_vec4, dt_idx, has_transfer, layout_nchw, pixel_format, normalize,
            is_vec4 ? 1u : aa_x, is_vec4 ? 1u : aa_y,
            (is_vec4 || is_bgra) ? 1u : c_aa_x, (is_vec4 || is_bgra) ? 1u : c_aa_y,
            is_vec4 ? 0u : rot_code);
        {
            std::lock_guard<std::mutex> lk(pso_mutex);
            auto it = pso_cache.find(key);
            if (it != pso_cache.end()) {
                return it->second;
            }
        }
        id<MTLComputePipelineState> compiled = compile_specialized_pso(
            device, library, is_bgra, is_vec4, dt_idx, has_transfer, layout_nchw, pixel_format,
            normalize, aa_x, aa_y, c_aa_x, c_aa_y, rot_code);
        if (compiled == nil) {
            out_cached = false;
            return nil;
        }
        std::lock_guard<std::mutex> lk(pso_mutex);
        constexpr size_t kMaxPsoCacheEntries = 1024u;
        if (pso_cache.size() >= kMaxPsoCacheEntries) {
            auto it = pso_cache.find(key);
            if (it != pso_cache.end()) {
                return it->second;
            }
            out_cached = false;
            return compiled;
        }
        auto [it, inserted] = pso_cache.emplace(key, compiled);
        return it->second;
    }

    void wait_all_internal() {
        if (in_flight_count.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::unique_lock<std::mutex> lk(wait_mutex);
        active_waiters.fetch_add(1, std::memory_order_seq_cst);
        wait_cv.wait(lk, [&]() {
            return in_flight_count.load(std::memory_order_seq_cst) == 0;
        });
        active_waiters.fetch_sub(1, std::memory_order_release);
    }

    ~Impl() {
        wait_all_internal();
        {
            std::lock_guard<std::mutex> lk(cache_mutex);
            if (texture_cache != nullptr) {
                CVMetalTextureCacheFlush(texture_cache, 0);
                CFRelease(texture_cache);
                texture_cache = nullptr;
            }
        }
        @autoreleasepool {
            {
                std::lock_guard<std::mutex> lk(pso_mutex);
                pso_cache.clear();
            }
            library = nil;
            command_queue = nil;
            device = nil;
        }
    }
};

// -----------------------------------------------------------------------------
// MetalProcessor
// -----------------------------------------------------------------------------

MetalProcessor::MetalProcessor() : impl_(std::make_unique<Impl>()) {}

MetalProcessor::~MetalProcessor() {
    if (impl_) {
        wait_all();
    }
}

MetalProcessor::MetalProcessor(MetalProcessor&&) noexcept = default;
MetalProcessor& MetalProcessor::operator=(MetalProcessor&&) noexcept = default;

MetalProcessor& MetalProcessor::shared() {
    static MetalProcessor* instance = []() {
        auto* p = new MetalProcessor();
        p->init();
        return p;
    }();
    return *instance;
}

bool MetalProcessor::init() {
    if (!impl_) {
        return false;
    }
    if (impl_->initialized.load(std::memory_order_acquire)) {
        return true;
    }

    std::lock_guard<std::mutex> lk(impl_->init_mutex);
    if (impl_->initialized.load(std::memory_order_relaxed)) {
        return true;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return false;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueueWithMaxCommandBufferCount:256];
        if (queue == nil) {
            queue = [dev newCommandQueue];
        }
        if (queue == nil) {
            return false;
        }

        CVMetalTextureCacheRef cache = nullptr;
        CVReturn cvRes = CVMetalTextureCacheCreate(
            kCFAllocatorDefault, nullptr, dev, nullptr, &cache);
        if (cvRes != kCVReturnSuccess || cache == nullptr) {
            return false;
        }

        // Load embedded precompiled metallib via dispatch_data_create + newLibraryWithData.
        NSError* libErr = nil;
        dispatch_data_t libData = dispatch_data_create(
            embedded::kFusedPreprocessMetallib,
            embedded::kFusedPreprocessMetallibSize,
            nullptr,
            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [dev newLibraryWithData:libData error:&libErr];
        if (lib == nil) {
            lib = [dev newDefaultLibrary];
        }
        if (lib == nil) {
            CFRelease(cache);
            return false;
        }

        // Validate metallib by compiling one representative pipeline upfront.
        id<MTLComputePipelineState> sanity = compile_specialized_pso(
            dev, lib, /*is_bgra=*/false, /*is_vec4=*/false, /*dt_idx=*/0u,
            /*has_transfer=*/false, /*layout_nchw=*/false, /*pixel_format=*/0u,
            /*normalize=*/false, /*aa_x=*/1u, /*aa_y=*/1u, /*c_aa_x=*/1u, /*c_aa_y=*/1u,
            /*rot_code=*/0u);
        if (sanity == nil) {
            CFRelease(cache);
            return false;
        }

        impl_->device = dev;
        impl_->command_queue = queue;
        impl_->library = lib;
        {
            std::lock_guard<std::mutex> plk(impl_->pso_mutex);
            impl_->pso_cache.emplace(
                make_pso_key(false, false, 0u, false, false, 0u, false, 1u, 1u, 1u, 1u, 0u),
                sanity);
        }
        {
            std::lock_guard<std::mutex> clk(impl_->cache_mutex);
            impl_->texture_cache = cache;
        }
        impl_->initialized.store(true, std::memory_order_release);
    }

    return true;
}

bool MetalProcessor::is_initialized() const noexcept {
    return impl_ && impl_->initialized.load(std::memory_order_acquire);
}

void* MetalProcessor::mtl_device_handle() const noexcept {
    if (!is_initialized()) {
        return nullptr;
    }
    return (__bridge void*)impl_->device;
}

uint64_t MetalProcessor::enqueue_frame(void* cv_pixel_buffer,
                                       const PreprocessConfig& cfg,
                                       BufferSlot& dst_slot,
                                       size_t dst_elem_offset,
                                       void* sample_buffer_to_retain_until_complete) {
    return enqueue_frame_internal(
        cv_pixel_buffer,
        cfg,
        dst_slot,
        dst_slot.weak_from_this().lock(),
        dst_elem_offset,
        sample_buffer_to_retain_until_complete);
}

uint64_t MetalProcessor::enqueue_frame(void* cv_pixel_buffer,
                                       const PreprocessConfig& cfg,
                                       const std::shared_ptr<BufferSlot>& dst_slot,
                                       size_t dst_elem_offset,
                                       void* sample_buffer_to_retain_until_complete) {
    if (!dst_slot) {
        return 0;
    }
    return enqueue_frame_internal(
        cv_pixel_buffer,
        cfg,
        *dst_slot,
        dst_slot,
        dst_elem_offset,
        sample_buffer_to_retain_until_complete);
}

uint64_t MetalProcessor::enqueue_frame_internal(void* cv_pixel_buffer,
                                                const PreprocessConfig& cfg,
                                                BufferSlot& dst_slot,
                                                std::shared_ptr<BufferSlot> slot_keepalive,
                                                size_t dst_elem_offset,
                                                void* sample_buffer_to_retain_until_complete) {
    if (cv_pixel_buffer == nullptr || dst_slot.mtl_buffer_handle() == nullptr) {
        return 0;
    }
    if (!validate_preprocess_config(cfg)) {
        return 0;
    }
    if (!is_initialized() && !init()) {
        return 0;
    }

    CVPixelBufferRef pb = static_cast<CVPixelBufferRef>(cv_pixel_buffer);
    const OSType pix_fmt = CVPixelBufferGetPixelFormatType(pb);

    bool is_bgra = false;
    bool is_10bit = false;
    bool is_float_bgra = false;
    MTLPixelFormat plane0_fmt = MTLPixelFormatInvalid;
    MTLPixelFormat plane1_fmt = MTLPixelFormatInvalid;

    float y_off = 0.0f;
    float y_scale = 1.0f;
    float c_off = 0.5f;
    float c_scale = 1.0f;

    PreprocessUniforms u{};
    u.dst_elem_offset = static_cast<uint64_t>(dst_elem_offset);

    switch (pix_fmt) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:  // '420v'
            plane0_fmt = MTLPixelFormatR8Unorm;
            plane1_fmt = MTLPixelFormatRG8Unorm;
            y_off = 16.0f / 255.0f;
            y_scale = 255.0f / 219.0f;
            c_off = 128.0f / 255.0f;
            c_scale = 255.0f / 224.0f;
            break;

        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:  // '420f'
            plane0_fmt = MTLPixelFormatR8Unorm;
            plane1_fmt = MTLPixelFormatRG8Unorm;
            y_off = 0.0f;
            y_scale = 1.0f;
            c_off = 128.0f / 255.0f;
            c_scale = 1.0f;
            break;

        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange:  // 'x420' (P010 Video Range)
            plane0_fmt = MTLPixelFormatR16Unorm;
            plane1_fmt = MTLPixelFormatRG16Unorm;
            y_off = 4096.0f / 65535.0f;
            y_scale = 65535.0f / 56064.0f;
            c_off = 32768.0f / 65535.0f;
            c_scale = 65535.0f / 57344.0f;
            is_10bit = true;
            break;

        case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange:  // 'x42f' (P010 Full Range)
            plane0_fmt = MTLPixelFormatR16Unorm;
            plane1_fmt = MTLPixelFormatRG16Unorm;
            y_off = 0.0f;
            y_scale = 65535.0f / 65472.0f;
            c_off = 32768.0f / 65535.0f;
            c_scale = 65535.0f / 65472.0f;
            is_10bit = true;
            break;

        case kCVPixelFormatType_32BGRA:  // 'BGRA'
            plane0_fmt = MTLPixelFormatBGRA8Unorm;
            is_bgra = true;
            break;

        case kCVPixelFormatType_64RGBAHalf:  // 'RGhA'
            plane0_fmt = MTLPixelFormatRGBA16Float;
            is_bgra = true;
            is_float_bgra = true;
            break;

        default:
            return 0;
    }

    // Query exact per-plane dimensions (NEVER assume width / 2 on odd resolutions!).
    size_t y_w = 0;
    size_t y_h = 0;
    size_t uv_w = 0;
    size_t uv_h = 0;
    if (is_bgra) {
        y_w = CVPixelBufferGetWidth(pb);
        y_h = CVPixelBufferGetHeight(pb);
    } else {
        if (CVPixelBufferGetPlaneCount(pb) < 2) {
            return 0;
        }
        y_w = CVPixelBufferGetWidthOfPlane(pb, 0);
        y_h = CVPixelBufferGetHeightOfPlane(pb, 0);
        uv_w = CVPixelBufferGetWidthOfPlane(pb, 1);
        uv_h = CVPixelBufferGetHeightOfPlane(pb, 1);
        if (uv_w == 0 || uv_h == 0) {
            return 0;
        }
    }
    if (y_w == 0 || y_h == 0) {
        return 0;
    }

    // Clean aperture rect (excludes macroblock padding / odd-resolution edge borders).
    CGRect clean = CVImageBufferGetCleanRect(pb);
    double cx = clean.origin.x;
    double cy = clean.origin.y;
    double cw = clean.size.width;
    double ch = clean.size.height;
    if (cw <= 0.0 || ch <= 0.0 || cx < 0.0 || cy < 0.0 ||
        cx + cw > static_cast<double>(y_w) + 0.5 ||
        cy + ch > static_cast<double>(y_h) + 0.5) {
        cx = 0.0;
        cy = 0.0;
        cw = static_cast<double>(y_w);
        ch = static_cast<double>(y_h);
    } else {
        cx = std::clamp(cx, 0.0, static_cast<double>(y_w));
        cy = std::clamp(cy, 0.0, static_cast<double>(y_h));
        cw = std::clamp(cw, 1.0, static_cast<double>(y_w) - cx);
        ch = std::clamp(ch, 1.0, static_cast<double>(y_h) - cy);
    }

    const int32_t src_w = std::max<int32_t>(1, static_cast<int32_t>(std::lround(cw)));
    const int32_t src_h = std::max<int32_t>(1, static_cast<int32_t>(std::lround(ch)));

    const int32_t rot_deg = (cfg.rotation >= 0) ? normalize_rotation_deg(cfg.rotation) : 0;
    const uint32_t rot_code = static_cast<uint32_t>(rot_deg / 90);
    const bool swap_wh = (rot_code == 1u || rot_code == 3u);
    const int32_t oriented_w = swap_wh ? src_h : src_w;
    const int32_t oriented_h = swap_wh ? src_w : src_h;

    int32_t dst_w = 0;
    int32_t dst_h = 0;
    cfg.resolve_dimensions(oriented_w, oriented_h, dst_w, dst_h);
    if (dst_w <= 0 || dst_h <= 0 ||
        dst_w > kMaxOutputDimension || dst_h > kMaxOutputDimension) {
        return 0;
    }

    // Validate destination MTLBuffer capacity before touching GPU memory.
    size_t frame_elems = 0;
    if (!cfg.try_frame_elements(dst_w, dst_h, frame_elems)) {
        return 0;
    }
    const size_t elem_bytes = dtype_size(cfg.dtype);
    if (dst_elem_offset > std::numeric_limits<size_t>::max() - frame_elems) {
        return 0;
    }
    size_t required_bytes = 0;
    if (!checked_mul_size(dst_elem_offset + frame_elems, elem_bytes, required_bytes)) {
        return 0;
    }
    if (required_bytes > dst_slot.capacity_bytes()) {
        return 0;
    }

    u.dst_width = static_cast<uint32_t>(dst_w);
    u.dst_height = static_cast<uint32_t>(dst_h);
    u.pixel_format = static_cast<uint32_t>(cfg.format);
    u.layout = static_cast<uint32_t>(cfg.layout);

    // Clean aperture UV transform + edge clamp bounds for Y (or BGRA) plane.
    const float fy_w = static_cast<float>(y_w);
    const float fy_h = static_cast<float>(y_h);
    const float fcx = static_cast<float>(cx);
    const float fcy = static_cast<float>(cy);
    const float fcw = static_cast<float>(cw);
    const float fch = static_cast<float>(ch);

    u.y_uv_rect[0] = fcx / fy_w;
    u.y_uv_rect[1] = fcy / fy_h;
    u.y_uv_rect[2] = fcw / fy_w;
    u.y_uv_rect[3] = fch / fy_h;

    float y_min_x = (fcx + 0.5f) / fy_w;
    float y_max_x = (fcx + fcw - 0.5f) / fy_w;
    float y_min_y = (fcy + 0.5f) / fy_h;
    float y_max_y = (fcy + fch - 0.5f) / fy_h;
    if (y_min_x > y_max_x) {
        y_min_x = y_max_x = (fcx + 0.5f * fcw) / fy_w;
    }
    if (y_min_y > y_max_y) {
        y_min_y = y_max_y = (fcy + 0.5f * fch) / fy_h;
    }
    u.y_uv_clamp[0] = y_min_x;
    u.y_uv_clamp[1] = y_min_y;
    u.y_uv_clamp[2] = y_max_x;
    u.y_uv_clamp[3] = y_max_y;

    if (!is_bgra) {
        const float fuv_w = static_cast<float>(uv_w);
        const float fuv_h = static_cast<float>(uv_h);
        const float f2uv_w = 2.0f * fuv_w;
        const float f2uv_h = 2.0f * fuv_h;
        u.c_uv_rect[0] = fcx / f2uv_w;
        u.c_uv_rect[1] = fcy / f2uv_h;
        u.c_uv_rect[2] = fcw / f2uv_w;
        u.c_uv_rect[3] = fch / f2uv_h;

        float c_min_x = (0.5f * fcx + 0.5f) / fuv_w;
        float c_max_x = (0.5f * (fcx + fcw) - 0.5f) / fuv_w;
        float c_min_y = (0.5f * fcy + 0.5f) / fuv_h;
        float c_max_y = (0.5f * (fcy + fch) - 0.5f) / fuv_h;
        if (c_min_x > c_max_x) {
            c_min_x = c_max_x = (0.5f * (fcx + 0.5f * fcw)) / fuv_w;
        }
        if (c_min_y > c_max_y) {
            c_min_y = c_max_y = (0.5f * (fcy + 0.5f * fch)) / fuv_h;
        }
        u.c_uv_clamp[0] = c_min_x;
        u.c_uv_clamp[1] = c_min_y;
        u.c_uv_clamp[2] = c_max_x;
        u.c_uv_clamp[3] = c_max_y;
    }

    // Adaptive hardware bilinear antialiasing (luma + half-resolution-aware chroma):
    // For 90°/270° rotation, source X maps to output Y (dst_h) and source Y maps to output X (dst_w).
    const float scale_x = fcw / static_cast<float>(swap_wh ? dst_h : dst_w);
    const float scale_y = fch / static_cast<float>(swap_wh ? dst_w : dst_h);
    u.aa_taps_x = 1u;
    u.aa_taps_y = 1u;
    u.c_aa_taps_x = 1u;
    u.c_aa_taps_y = 1u;
    if (cfg.resize_mode == ResizeMode::AUTO_ANTIALIAS && std::max(scale_x, scale_y) > 2.0f) {
        if (scale_x > 2.0f) {
            u.aa_taps_x = std::min<uint32_t>(
                8u, std::max<uint32_t>(4u, static_cast<uint32_t>(std::ceil(scale_x * 0.5f))));
        }
        if (scale_y > 2.0f) {
            u.aa_taps_y = std::min<uint32_t>(
                8u, std::max<uint32_t>(4u, static_cast<uint32_t>(std::ceil(scale_y * 0.5f))));
        }
        // Chroma plane is half-res (4:2:0): each bilinear tap covers 2x2 chroma = 4x4 luma texels.
        const float c_scale_x = scale_x * 0.5f;
        const float c_scale_y = scale_y * 0.5f;
        if (c_scale_x > 1.0f) {
            u.c_aa_taps_x = std::min<uint32_t>(
                5u, std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(c_scale_x * 0.5f))));
        }
        if (c_scale_y > 1.0f) {
            u.c_aa_taps_y = std::min<uint32_t>(
                5u, std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(c_scale_y * 0.5f))));
        }
    }

    u.inv_params[0] = 1.0f / static_cast<float>(dst_w);
    u.inv_params[1] = 1.0f / static_cast<float>(dst_h);
    u.inv_params[2] = 1.0f / static_cast<float>(u.aa_taps_x * u.aa_taps_y);
    u.inv_params[3] = 1.0f / static_cast<float>(u.c_aa_taps_x * u.c_aa_taps_y);

    // Inspect CVBuffer color metadata attachments (CVBufferCopyAttachment returns +1 retained!).
    CFTypeRef matrixRef = CVBufferCopyAttachment(pb, kCVImageBufferYCbCrMatrixKey, nullptr);
    CFTypeRef primariesRef = CVBufferCopyAttachment(pb, kCVImageBufferColorPrimariesKey, nullptr);
    CFTypeRef transferRef = CVBufferCopyAttachment(pb, kCVImageBufferTransferFunctionKey, nullptr);

    const bool is_bt2020_primaries =
        primariesRef != nullptr && CFEqual(primariesRef, kCVImageBufferColorPrimaries_ITU_R_2020);
    const bool is_p3_primaries =
        primariesRef != nullptr && CFEqual(primariesRef, kCVImageBufferColorPrimaries_P3_D65);
    const bool is_hlg =
        transferRef != nullptr && CFEqual(transferRef, kCVImageBufferTransferFunction_ITU_R_2100_HLG);
    const bool is_pq =
        transferRef != nullptr && CFEqual(transferRef, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ);

    // Select YCbCr -> R'G'B' matrix and fold range unpacking on CPU.
    bool matrix_is_bt2020 = false;
    const Mat3* selected_ycbcr = &kYCbCrBT709;
    if (matrixRef != nullptr && CFEqual(matrixRef, kCVImageBufferYCbCrMatrix_ITU_R_2020)) {
        selected_ycbcr = &kYCbCrBT2020;
        matrix_is_bt2020 = true;
    } else if (matrixRef != nullptr && CFEqual(matrixRef, kCVImageBufferYCbCrMatrix_ITU_R_709_2)) {
        selected_ycbcr = &kYCbCrBT709;
    } else if (matrixRef != nullptr && CFEqual(matrixRef, kCVImageBufferYCbCrMatrix_ITU_R_601_4)) {
        selected_ycbcr = &kYCbCrBT601;
    } else if (matrixRef != nullptr && CFEqual(matrixRef, kCVImageBufferYCbCrMatrix_SMPTE_240M_1995)) {
        selected_ycbcr = &kYCbCrSMPTE240M;
    } else {
        if (is_bt2020_primaries || is_hlg || is_pq ||
            (is_10bit && primariesRef == nullptr && transferRef == nullptr)) {
            selected_ycbcr = &kYCbCrBT2020;
            matrix_is_bt2020 = true;
        } else if (src_h >= 720 || src_w >= 1280) {
            selected_ycbcr = &kYCbCrBT709;
        } else {
            selected_ycbcr = &kYCbCrBT601;
        }
    }
    if (!is_bgra) {
        fold_ycbcr_matrix(
            *selected_ycbcr, y_off, y_scale, c_off, c_scale,
            u.ycbcr_row0, u.ycbcr_row1, u.ycbcr_row2);
    }

    // Select HDR transfer + linear gamut mapping.
    copy_mat3(kGamutIdentity, u.gamut_row0, u.gamut_row1, u.gamut_row2);
    u.transfer_mode = kTransferNone;

    if (cfg.color_space == ColorSpace::SRGB && (!is_bgra || is_float_bgra)) {
        if (is_hlg) {
            u.transfer_mode = kTransferHLGToSRGB;
            if (is_bt2020_primaries || (!is_p3_primaries && matrix_is_bt2020)) {
                copy_mat3(kGamutBT2020ToBT709, u.gamut_row0, u.gamut_row1, u.gamut_row2);
            } else if (is_p3_primaries) {
                copy_mat3(kGamutP3ToBT709, u.gamut_row0, u.gamut_row1, u.gamut_row2);
            }
        } else if (is_pq) {
            u.transfer_mode = kTransferPQToSRGB;
            if (is_bt2020_primaries || (!is_p3_primaries && matrix_is_bt2020)) {
                copy_mat3(kGamutBT2020ToBT709, u.gamut_row0, u.gamut_row1, u.gamut_row2);
            } else if (is_p3_primaries) {
                copy_mat3(kGamutP3ToBT709, u.gamut_row0, u.gamut_row1, u.gamut_row2);
            }
        } else if (is_bt2020_primaries) {
            u.transfer_mode = kTransferSDRGamutToSRGB;
            copy_mat3(kGamutBT2020ToBT709, u.gamut_row0, u.gamut_row1, u.gamut_row2);
        } else if (is_p3_primaries) {
            u.transfer_mode = kTransferSDRGamutToSRGB;
            copy_mat3(kGamutP3ToBT709, u.gamut_row0, u.gamut_row1, u.gamut_row2);
        }
    }

    if (matrixRef != nullptr) CFRelease(matrixRef);
    if (primariesRef != nullptr) CFRelease(primariesRef);
    if (transferRef != nullptr) CFRelease(transferRef);

    // Normalization parameters (validated non-zero finite in validate_preprocess_config above).
    if (cfg.normalize.enabled) {
        u.normalize_enabled = 1u;
        for (int i = 0; i < 3; ++i) {
            u.norm_mean[i] = cfg.normalize.mean[i];
            u.norm_inv_std[i] = 1.0f / cfg.normalize.std[i];
        }
        u.norm_mean[3] = 0.0f;
        u.norm_inv_std[3] = 1.0f;
    } else {
        u.normalize_enabled = 0u;
        u.norm_mean[0] = u.norm_mean[1] = u.norm_mean[2] = u.norm_mean[3] = 0.0f;
        u.norm_inv_std[0] = u.norm_inv_std[1] = u.norm_inv_std[2] = u.norm_inv_std[3] = 1.0f;
    }

    // Choose specialized pipeline key (compile-time unrolled AA taps, rotation & vec4 eligibility).
    const bool is_1x1 = (u.aa_taps_x <= 1u && u.aa_taps_y <= 1u);
    const bool use_vec4 =
        (!is_bgra && is_1x1 && rot_code == 0u && dst_w >= 4 && ((dst_w & 3) == 0) &&
         ((dst_elem_offset & 3u) == 0u));

    const uint32_t dt_idx = dtype_index(cfg.dtype);
    bool pso_cached = true;
    id<MTLComputePipelineState> pso = impl_->get_or_compile_pso(
        is_bgra, use_vec4, dt_idx, u.transfer_mode != kTransferNone,
        cfg.layout == Layout::NCHW, u.pixel_format, cfg.normalize.enabled,
        u.aa_taps_x, u.aa_taps_y, u.c_aa_taps_x, u.c_aa_taps_y, rot_code, pso_cached);
    if (pso == nil) {
        return 0;
    }

    // Wrap IOSurface plane(s) in zero-copy Metal textures via CVMetalTextureCache.
    CVMetalTextureRef yTexRef = nullptr;
    CVMetalTextureRef uvTexRef = nullptr;
    {
        std::lock_guard<std::mutex> clk(impl_->cache_mutex);
        if (impl_->texture_cache == nullptr) {
            return 0;
        }
        if ((++impl_->enqueue_count & 63u) == 0u) {
            CVMetalTextureCacheFlush(impl_->texture_cache, 0);
        }

        CVReturn r0 = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            impl_->texture_cache,
            pb,
            nullptr,
            plane0_fmt,
            y_w,
            y_h,
            0,
            &yTexRef);
        if (r0 != kCVReturnSuccess || yTexRef == nullptr) {
            return 0;
        }

        if (!is_bgra) {
            CVReturn r1 = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault,
                impl_->texture_cache,
                pb,
                nullptr,
                plane1_fmt,
                uv_w,
                uv_h,
                1,
                &uvTexRef);
            if (r1 != kCVReturnSuccess || uvTexRef == nullptr) {
                CFRelease(yTexRef);
                return 0;
            }
        }
    }

    // Retain CoreVideo buffers synchronously until the Metal GPU command buffer completes.
    CVPixelBufferRef retainedPB = pb;
    CFRetain(retainedPB);
    CFTypeRef retainedSB = sample_buffer_to_retain_until_complete;
    if (retainedSB != nullptr) {
        CFRetain(retainedSB);
    }

    // Allocate lock-free monotonic ticket; wait only if ring slot from 512 frames ago is still busy.
    const uint64_t ticket = impl_->next_ticket.fetch_add(1, std::memory_order_relaxed) + 1u;
    const size_t ring_idx = static_cast<size_t>(ticket & kTicketRingMask);
    if (ticket > kTicketRingSize) {
        const uint64_t prev_ticket = ticket - kTicketRingSize;
        if (impl_->completed_ring[ring_idx].load(std::memory_order_acquire) < prev_ticket) {
            (void)wait_ticket(prev_ticket);
        }
    }
    impl_->in_flight_count.fetch_add(1, std::memory_order_acq_rel);

    // Track in-flight GPU work and capture shared_ptr keepalive inline (no heap new/delete).
    dst_slot.begin_gpu_work();
    BufferSlot* slot_raw = &dst_slot;
    Impl* impl_ptr = impl_.get();

    auto complete_ticket = [impl_ptr, ring_idx, ticket]() noexcept {
        impl_ptr->completed_ring[ring_idx].store(ticket, std::memory_order_seq_cst);
        impl_ptr->in_flight_count.fetch_sub(1, std::memory_order_seq_cst);
        if (impl_ptr->active_waiters.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(impl_ptr->wait_mutex);
            impl_ptr->wait_cv.notify_all();
        }
    };

    auto cleanup_on_error = [&]() {
        if (yTexRef != nullptr) CFRelease(yTexRef);
        if (uvTexRef != nullptr) CFRelease(uvTexRef);
        if (retainedPB != nullptr) CFRelease(retainedPB);
        if (retainedSB != nullptr) CFRelease(retainedSB);
        slot_raw->end_gpu_work();
        slot_keepalive.reset();
        complete_ticket();
    };

    bool committed = false;
    @autoreleasepool {
        id<MTLTexture> yTex = CVMetalTextureGetTexture(yTexRef);
        id<MTLTexture> uvTex = (!is_bgra) ? CVMetalTextureGetTexture(uvTexRef) : nil;
        if (yTex == nil || (!is_bgra && uvTex == nil)) {
            cleanup_on_error();
            return 0;
        }

        id<MTLCommandBuffer> cmdBuf = pso_cached
            ? [impl_->command_queue commandBufferWithUnretainedReferences]
            : [impl_->command_queue commandBuffer];
        if (cmdBuf == nil) {
            cmdBuf = [impl_->command_queue commandBuffer];
        }
        if (cmdBuf == nil) {
            cleanup_on_error();
            return 0;
        }

        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
        if (encoder == nil) {
            cleanup_on_error();
            return 0;
        }

        id<MTLBuffer> __unsafe_unretained dstBuf =
            (__bridge id<MTLBuffer>)dst_slot.mtl_buffer_handle();

        [encoder setComputePipelineState:pso];
        [encoder setTexture:yTex atIndex:0];
        if (!is_bgra) {
            [encoder setTexture:uvTex atIndex:1];
        }
        [encoder setBuffer:dstBuf offset:0 atIndex:0];
        [encoder setBytes:&u length:sizeof(u) atIndex:1];

        NSUInteger grid_w = use_vec4 ? static_cast<NSUInteger>(dst_w / 4) : static_cast<NSUInteger>(dst_w);
        NSUInteger grid_h = static_cast<NSUInteger>(dst_h);
        NSUInteger tg_w = 16;
        NSUInteger tg_h = 16;
        if (use_vec4) {
            tg_w = 16;
            tg_h = 8;
        } else if (grid_w * grid_h <= 256u * 256u) {
            // Smaller threadgroups improve core utilization across 16-20 GPU cores on 224x224 outputs.
            tg_w = 8;
            tg_h = 8;
        }
        const MTLSize gridSize = MTLSizeMake(grid_w, grid_h, 1);
        const MTLSize tgSize = MTLSizeMake(tg_w, tg_h, 1);
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [encoder endEncoding];

        // Pure C++/CFRelease completion handler — NEVER touches Python or GIL!
        __block std::shared_ptr<BufferSlot> block_keepalive = std::move(slot_keepalive);
        [cmdBuf addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cb) {
            if (yTexRef != nullptr) CFRelease(yTexRef);
            if (uvTexRef != nullptr) CFRelease(uvTexRef);
            if (retainedPB != nullptr) CFRelease(retainedPB);
            if (retainedSB != nullptr) CFRelease(retainedSB);

            slot_raw->end_gpu_work();
            block_keepalive.reset();

            bool injected = false;
            {
                int32_t exp = impl_ptr->inject_error_count.load(std::memory_order_acquire);
                while (exp > 0) {
                    if (impl_ptr->inject_error_count.compare_exchange_weak(
                            exp, exp - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                        injected = true;
                        break;
                    }
                }
            }

            const MTLCommandBufferStatus cb_status = cb.status;
            NSError* cb_err = cb.error;
            if (injected || cb_status == MTLCommandBufferStatusError || cb_err != nil) {
                std::string err_msg;
                if (injected && cb_status != MTLCommandBufferStatusError && cb_err == nil) {
                    std::lock_guard<std::mutex> elk(impl_ptr->error_mutex);
                    err_msg = impl_ptr->inject_error_msg.empty()
                                  ? "Injected Metal command buffer error"
                                  : impl_ptr->inject_error_msg;
                } else {
                    err_msg = "Metal command buffer execution failed (status=" +
                              std::to_string(static_cast<long>(cb_status)) + ")";
                    if (cb_err != nil) {
                        if (cb_err.localizedDescription != nil) {
                            err_msg += ": ";
                            err_msg += cb_err.localizedDescription.UTF8String;
                        }
                        if (cb_err.domain != nil) {
                            err_msg += " [domain=";
                            err_msg += cb_err.domain.UTF8String;
                            err_msg += ", code=" +
                                       std::to_string(static_cast<long>(cb_err.code)) + "]";
                        }
                    }
                }
                impl_ptr->record_ticket_error(ticket, std::move(err_msg));
            }

            impl_ptr->completed_ring[ring_idx].store(ticket, std::memory_order_seq_cst);
            impl_ptr->in_flight_count.fetch_sub(1, std::memory_order_seq_cst);
            if (impl_ptr->active_waiters.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(impl_ptr->wait_mutex);
                impl_ptr->wait_cv.notify_all();
            }
        }];

        [cmdBuf commit];
        committed = true;
    }

    return committed ? ticket : 0;
}

bool MetalProcessor::wait_ticket(uint64_t ticket, std::string* out_error) {
    if (ticket == 0 || !impl_) {
        return true;
    }
    const size_t ring_idx = static_cast<size_t>(ticket & kTicketRingMask);
    // Lock-free fast path (already completed on GPU).
    if (impl_->completed_ring[ring_idx].load(std::memory_order_acquire) < ticket) {
        std::unique_lock<std::mutex> lk(impl_->wait_mutex);
        impl_->active_waiters.fetch_add(1, std::memory_order_seq_cst);
        impl_->wait_cv.wait(lk, [&]() {
            return impl_->completed_ring[ring_idx].load(std::memory_order_seq_cst) >= ticket;
        });
        impl_->active_waiters.fetch_sub(1, std::memory_order_release);
    }

    if (impl_->error_count.load(std::memory_order_acquire) == 0) {
        return true;
    }
    std::lock_guard<std::mutex> elk(impl_->error_mutex);
    auto it = impl_->failed_tickets.find(ticket);
    if (it != impl_->failed_tickets.end()) {
        if (out_error != nullptr) {
            *out_error = it->second;
        }
        impl_->failed_tickets.erase(it);
        if (impl_->error_count.load(std::memory_order_relaxed) > 0) {
            impl_->error_count.fetch_sub(1, std::memory_order_release);
        }
        return false;
    }
    return true;
}

void MetalProcessor::wait_all() {
    if (!impl_) {
        return;
    }
    impl_->wait_all_internal();
}

void MetalProcessor::flush_cache() {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> clk(impl_->cache_mutex);
    if (impl_->texture_cache != nullptr) {
        CVMetalTextureCacheFlush(impl_->texture_cache, 0);
    }
}

void MetalProcessor::debug_inject_completion_error(int32_t count, const std::string& message) {
    if (!impl_) {
        return;
    }
    {
        std::lock_guard<std::mutex> elk(impl_->error_mutex);
        impl_->inject_error_msg = message;
    }
    impl_->inject_error_count.store(count > 0 ? count : 0, std::memory_order_release);
}

}  // namespace metalcv
