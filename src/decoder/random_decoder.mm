#import <AVFoundation/AVFoundation.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bitstream_utils.hpp"
#include "metalcv/buffer_pool.hpp"
#include "metalcv/decoder.hpp"
#include "metalcv/metal_processor.hpp"

namespace metalcv {

namespace {

constexpr size_t kMaxParallelSessions = 8u;

enum SampleFlags : uint8_t {
    kFlagFullSync = 1u << 0,
    kFlagPartialSync = 1u << 1,
    kFlagDroppable = 1u << 2,
    kFlagIndicatesHasDep = 1u << 3,
    kFlagHasDep = 1u << 4,
    kFlagUsesAssetUrl = 1u << 5,
    kFlagLeadingPic = 1u << 6,
};

struct SampleMeta {
    int64_t decode_idx = 0;
    int64_t pts_idx = 0;
    CMTime pts = kCMTimeInvalid;
    CMTime dts = kCMTimeInvalid;
    CMTime duration = kCMTimeInvalid;
    int64_t storage_offset = -1;
    int64_t storage_length = 0;
    int64_t keyframe_decode_idx = 0;
    int64_t prev_keyframe_decode_idx = 0;
    uint16_t fmt_idx = 0;
    uint8_t flags = 0;
    // Cached tri-state for non-reference skip check: 0=unknown, 1=skippable, 2=must_decode
    uint8_t nonref_cache = 0;
};

struct CachedHevcFrame {
    // 0 = unparsed, 1 = parsed & valid, 2 = parsed & unusable for RPS pruning
    uint8_t state = 0;
    bool is_idr = false;
    bool is_bla = false;
    bool is_cra = false;
    bool is_leading = false;
    bool is_sublayer_nonref = false;
    bool has_long_term = false;
    bool has_inband_ps = false;
    bool has_modified_inband_ps = false;
    uint8_t temporal_id = 0;
    uint32_t log2_max_poc_lsb = 8;
    int32_t poc_lsb = 0;
    std::vector<int32_t> delta_pocs;
};

struct BatchDecodeContext {
    std::shared_ptr<BufferSlot> batch_slot;
    PreprocessConfig resolved_cfg{};
    size_t frame_elems = 0;
    CFStringRef explicit_ycbcr_matrix = nullptr;
    CFStringRef explicit_color_primaries = nullptr;
    CFStringRef explicit_transfer_function = nullptr;

    std::mutex mutex;
    std::vector<uint64_t> tickets;
    OSStatus first_error = noErr;
    std::string error_msg;
};

struct TargetDispatch {
    BatchDecodeContext* ctx = nullptr;
    int64_t decode_idx = 0;
    std::vector<size_t> out_positions;
    std::atomic<bool> delivered{false};
};

struct DecodeSpan {
    int64_t start_decode_idx = 0;
    int64_t end_decode_idx = 0;
    int64_t span_start_keyframe_idx = 0;
    int64_t gop_keyframe_idx = 0;
    bool resume_from_dpb = false;
    std::vector<size_t> target_indices;  // indices into BatchTargets array
    // Planned minimal decode list (sorted ascending) when pre-planned via RPS/nonref skip.
    std::vector<int64_t> keep_list;
    bool used_rps_pruning = false;
    uint64_t est_bytes = 0;
};

void vt_decompression_callback(void* /*decompressionOutputRefCon*/,
                               void* sourceFrameRefCon,
                               OSStatus status,
                               VTDecodeInfoFlags /*infoFlags*/,
                               CVImageBufferRef imageBuffer,
                               CMTime /*presentationTimeStamp*/,
                               CMTime /*presentationDuration*/) {
    if (sourceFrameRefCon == nullptr) {
        return;
    }

    auto* target = static_cast<TargetDispatch*>(sourceFrameRefCon);
    BatchDecodeContext* ctx = target->ctx;
    try {
        if (status != noErr || imageBuffer == nullptr) {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            if (ctx->first_error == noErr) {
                ctx->first_error = (status != noErr) ? status : -1;
                ctx->error_msg = "VideoToolbox decompression failed (OSStatus=" +
                                 std::to_string(static_cast<int>(ctx->first_error)) + ")";
            }
            return;
        }

        @autoreleasepool {
            detail::patch_guessed_color_attachments(
                imageBuffer,
                ctx->explicit_ycbcr_matrix,
                ctx->explicit_color_primaries,
                ctx->explicit_transfer_function);
            auto& processor = MetalProcessor::shared();
            for (size_t out_pos : target->out_positions) {
                const size_t elem_offset = out_pos * ctx->frame_elems;
                const uint64_t ticket = processor.enqueue_frame(
                    imageBuffer, ctx->resolved_cfg, ctx->batch_slot, elem_offset, nullptr);
                std::lock_guard<std::mutex> lock(ctx->mutex);
                if (ticket == 0) {
                    if (ctx->first_error == noErr) {
                        ctx->first_error = -1;
                        ctx->error_msg = "MetalProcessor::enqueue_frame failed during get_batch";
                    }
                } else {
                    ctx->tickets.push_back(ticket);
                }
            }
            target->delivered.store(true, std::memory_order_release);
        }
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if (ctx->first_error == noErr) {
            ctx->first_error = -1;
            ctx->error_msg = e.what();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        if (ctx->first_error == noErr) {
            ctx->first_error = -1;
            ctx->error_msg = "Unknown exception in VideoToolbox batch callback";
        }
    }
}

// Fallback NAL inspector reading from a CMSampleBuffer's CMBlockBuffer when the sample
// is not stored contiguously in the primary media file.
bool inspect_samplebuffer_nal_is_nonref(CMSampleBufferRef sbuf,
                                        int nal_length_size,
                                        bool is_h264,
                                        bool is_hevc) noexcept {
    if (!sbuf || nal_length_size < 1 || nal_length_size > 4 || (!is_h264 && !is_hevc)) {
        return false;
    }
    CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sbuf);
    if (!block) {
        return false;
    }
    const size_t total_len = CMBlockBufferGetDataLength(block);
    if (total_len <= static_cast<size_t>(nal_length_size)) {
        return false;
    }

    size_t pos = 0;
    bool found_vcl = false;
    constexpr int kMaxNalUnitsToScan = 64;

    for (int iter = 0; iter < kMaxNalUnitsToScan && pos + nal_length_size + 1 <= total_len;
         ++iter) {
        uint8_t hdr[5];
        if (CMBlockBufferCopyDataBytes(block, pos, static_cast<size_t>(nal_length_size + 1), hdr) !=
            kCMBlockBufferNoErr) {
            return false;
        }
        const uint64_t nal_len = detail::read_big_endian_uint(hdr, nal_length_size);
        if (nal_len == 0 || pos + static_cast<size_t>(nal_length_size) + nal_len > total_len) {
            return false;
        }
        const uint8_t nal_byte = hdr[nal_length_size];
        if (is_h264) {
            const uint8_t nal_type = nal_byte & 0x1Fu;
            const uint8_t nal_ref_idc = (nal_byte >> 5) & 0x03u;
            if (nal_type == 7u || nal_type == 8u) return false;
            if (nal_type >= 1u && nal_type <= 5u) {
                found_vcl = true;
                if (nal_ref_idc != 0u) return false;
            }
        } else if (is_hevc) {
            const uint8_t nal_type = (nal_byte >> 1) & 0x3Fu;
            if (nal_type == 32u || nal_type == 33u || nal_type == 34u) return false;
            if (nal_type <= 31u) {
                found_vcl = true;
                const bool is_non_ref = (nal_type == 0u || nal_type == 2u || nal_type == 4u ||
                                         nal_type == 6u || nal_type == 8u);
                if (!is_non_ref) return false;
            }
        }
        pos += static_cast<size_t>(nal_length_size) + static_cast<size_t>(nal_len);
    }

    return found_vcl;
}

}  // namespace

struct RandomAccessDecoder::Impl {
    std::mutex decode_mutex;
    std::mutex generator_mutex;
    mutable std::mutex error_mutex;
    mutable std::mutex meta_mutex;

    AVURLAsset* asset = nil;
    AVAssetTrack* track = nil;
    AVSampleBufferGenerator* generator = nil;
    AVSampleCursor* cursor = nil;
    int64_t cursor_decode_idx = 0;

    detail::MappedFile mapped_file;
    std::string file_path;

    // Deduplicated track format descriptions (typically 1 element for the whole track).
    std::vector<CMFormatDescriptionRef> format_descs;

    // Persistent multi-session VideoToolbox pool (created lazily on demand).
    std::array<VTDecompressionSessionRef, kMaxParallelSessions> vt_sessions{};
    std::array<uint16_t, kMaxParallelSessions> vt_session_fmt_idx{
        UINT16_MAX, UINT16_MAX, UINT16_MAX, UINT16_MAX,
        UINT16_MAX, UINT16_MAX, UINT16_MAX, UINT16_MAX};

    // Persistent worker thread pool (workers 1..kMaxParallelSessions-1; worker 0 = caller).
    std::mutex pool_mutex;
    std::condition_variable pool_cv;
    std::condition_variable pool_done_cv;
    std::vector<std::thread> worker_threads;
    bool pool_stop = false;
    uint64_t pool_generation = 0;
    size_t pool_active_workers = 0;
    bool pool_worker_error = false;
    std::string pool_worker_error_msg;
    std::function<void(size_t)> pool_task;

    VideoInfo info{};
    OSType preferred_pixel_format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    CFStringRef explicit_ycbcr_matrix = nullptr;
    CFStringRef explicit_color_primaries = nullptr;
    CFStringRef explicit_transfer_function = nullptr;
    bool is_h264 = false;
    bool is_hevc = false;
    bool is_av1 = false;
    int nal_length_size = 4;
    std::atomic<bool> opened{false};
    std::atomic<int64_t> cached_frame_count{0};
    std::string last_error;

    // HEVC SPS/PPS + lazily cached per-sample RPS metadata.
    detail::HevcParamSets hevc_ps;
    std::vector<CachedHevcFrame> hevc_cache;

    // Decode-order indexed sample table + visible presentation-order -> decode-order map & timestamps.
    std::vector<SampleMeta> samples;
    std::vector<int64_t> pts_to_decode;
    std::vector<std::pair<double, double>> frame_timestamps;

    // Persistent DPB state across consecutive synchronous single-frame calls (on vt_sessions[0]).
    bool dpb_valid = false;
    int64_t dpb_gop_keyframe = -1;
    int64_t dpb_last_decoded_idx = -1;

    ~Impl() { close(); }

    void set_error(const std::string& msg) {
        std::lock_guard<std::mutex> lk(error_mutex);
        last_error = msg;
    }

    void clear_error() {
        std::lock_guard<std::mutex> lk(error_mutex);
        last_error.clear();
    }

    std::string get_error() const {
        std::lock_guard<std::mutex> lk(error_mutex);
        return last_error;
    }

    VideoInfo get_info_snapshot() const {
        std::lock_guard<std::mutex> lk(meta_mutex);
        return info;
    }

    static size_t hw_parallel_sessions() noexcept {
        const size_t engines = detail::detect_hardware_media_engines();
        const size_t cap = (engines >= 4u) ? 8u : ((engines >= 2u) ? 6u : 4u);
        return std::min<size_t>(cap, kMaxParallelSessions);
    }

    void ensure_worker_pool_started() {
        if (!worker_threads.empty()) {
            return;
        }
        pool_stop = false;
        const size_t bg_count = hw_parallel_sessions() - 1u;
        worker_threads.reserve(bg_count);
        for (size_t wi = 1u; wi <= bg_count; ++wi) {
            worker_threads.emplace_back([this, wi]() {
                uint64_t seen_gen = 0;
                while (true) {
                    std::function<void(size_t)> fn;
                    {
                        std::unique_lock<std::mutex> lk(pool_mutex);
                        pool_cv.wait(lk, [&]() {
                            return pool_stop || pool_generation != seen_gen;
                        });
                        if (pool_stop) {
                            break;
                        }
                        seen_gen = pool_generation;
                        fn = pool_task;
                    }
                    try {
                        if (fn) {
                            fn(wi);
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lk(pool_mutex);
                        if (!pool_worker_error) {
                            pool_worker_error = true;
                            pool_worker_error_msg = e.what();
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(pool_mutex);
                        if (!pool_worker_error) {
                            pool_worker_error = true;
                            pool_worker_error_msg =
                                "Unknown exception in RandomAccessDecoder worker thread";
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(pool_mutex);
                        if (--pool_active_workers == 0) {
                            pool_done_cv.notify_one();
                        }
                    }
                }
            });
        }
    }

    void stop_worker_pool() {
        if (worker_threads.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pool_mutex);
            pool_stop = true;
        }
        pool_cv.notify_all();
        for (auto& th : worker_threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        worker_threads.clear();
        pool_task = nullptr;
    }

    void run_parallel_workers(size_t num_workers, std::function<void(size_t)> fn) {
        if (num_workers <= 1u) {
            fn(0u);
            return;
        }
        ensure_worker_pool_started();
        const size_t bg_threads = worker_threads.size();
        {
            std::lock_guard<std::mutex> lk(pool_mutex);
            pool_worker_error = false;
            pool_worker_error_msg.clear();
            pool_task = [num_workers, &fn](size_t wi) {
                if (wi < num_workers) {
                    fn(wi);
                }
            };
            pool_active_workers = bg_threads;
            ++pool_generation;
        }
        pool_cv.notify_all();

        // Calling thread executes worker 0 immediately with zero wakeup latency.
        fn(0u);

        bool had_error = false;
        std::string err_msg;
        {
            std::unique_lock<std::mutex> lk(pool_mutex);
            pool_done_cv.wait(lk, [&]() { return pool_active_workers == 0; });
            pool_task = nullptr;
            had_error = pool_worker_error;
            err_msg = std::move(pool_worker_error_msg);
            pool_worker_error = false;
        }
        if (had_error) {
            set_error(err_msg);
            throw std::runtime_error(err_msg);
        }
    }

    void destroy_vt_session(size_t w) {
        if (w < vt_sessions.size() && vt_sessions[w] != nullptr) {
            VTDecompressionSessionWaitForAsynchronousFrames(vt_sessions[w]);
            VTDecompressionSessionInvalidate(vt_sessions[w]);
            CFRelease(vt_sessions[w]);
            vt_sessions[w] = nullptr;
        }
        if (w < vt_session_fmt_idx.size()) {
            vt_session_fmt_idx[w] = UINT16_MAX;
        }
        if (w == 0u) {
            dpb_valid = false;
            dpb_gop_keyframe = -1;
            dpb_last_decoded_idx = -1;
        }
    }

    void destroy_all_vt_sessions() {
        for (size_t w = 0; w < vt_sessions.size(); ++w) {
            destroy_vt_session(w);
        }
    }

    bool ensure_vt_session(size_t w, CMFormatDescriptionRef fmt_desc, uint16_t fmt_idx = UINT16_MAX) {
        if (w >= vt_sessions.size() || !fmt_desc) {
            set_error("Missing CMFormatDescription for VTDecompressionSession");
            return false;
        }
        if (vt_sessions[w] != nullptr &&
            ((fmt_idx != UINT16_MAX && vt_session_fmt_idx[w] == fmt_idx) ||
             VTDecompressionSessionCanAcceptFormatDescription(vt_sessions[w], fmt_desc))) {
            if (fmt_idx != UINT16_MAX) {
                vt_session_fmt_idx[w] = fmt_idx;
            }
            return true;
        }

        destroy_vt_session(w);

        @autoreleasepool {
            NSDictionary* decoder_spec = @{
                (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder : @YES,
            };
            NSDictionary* dst_attrs =
                detail::make_pixel_buffer_attributes(preferred_pixel_format);

            VTDecompressionOutputCallbackRecord cb_rec{};
            cb_rec.decompressionOutputCallback = vt_decompression_callback;
            cb_rec.decompressionOutputRefCon = nullptr;

            VTDecompressionSessionRef new_session = nullptr;
            OSStatus status = VTDecompressionSessionCreate(
                kCFAllocatorDefault,
                fmt_desc,
                (__bridge CFDictionaryRef)decoder_spec,
                (__bridge CFDictionaryRef)dst_attrs,
                &cb_rec,
                &new_session);

            if (status != noErr || new_session == nullptr) {
                // Retry once with default decoder specification (allows supplemental/software
                // decoders on VMs or M1/M2 hosts where hardware-preferred spec fails).
                new_session = nullptr;
                status = VTDecompressionSessionCreate(
                    kCFAllocatorDefault,
                    fmt_desc,
                    nullptr,
                    (__bridge CFDictionaryRef)dst_attrs,
                    &cb_rec,
                    &new_session);
            }

            if (status != noErr || new_session == nullptr) {
                set_error("VTDecompressionSessionCreate failed with OSStatus " +
                          std::to_string(static_cast<int>(status)));
                return false;
            }

            vt_sessions[w] = new_session;
            vt_session_fmt_idx[w] = fmt_idx;
            if (w == 0u) {
                dpb_valid = false;
                dpb_gop_keyframe = -1;
                dpb_last_decoded_idx = -1;
            }
            return true;
        }
    }

    bool seek_cursor_locked(int64_t target_decode_idx) {
        if (!cursor) {
            cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
            cursor_decode_idx = 0;
            if (!cursor) {
                return false;
            }
        }
        const int64_t delta = target_decode_idx - cursor_decode_idx;
        if (delta != 0) {
            const int64_t moved = [cursor stepInDecodeOrderByCount:delta];
            cursor_decode_idx += moved;
        }
        if (cursor_decode_idx != target_decode_idx) {
            cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
            cursor_decode_idx = 0;
            if (!cursor) return false;
            if (target_decode_idx > 0) {
                const int64_t moved = [cursor stepInDecodeOrderByCount:target_decode_idx];
                cursor_decode_idx = moved;
            }
        }
        return cursor_decode_idx == target_decode_idx;
    }

    // Thread-safe sample buffer creation: zero-copy mmap fast path, AVSampleBufferGenerator fallback.
    CMSampleBufferRef create_sample_buffer_at(int64_t decode_idx) {
        const SampleMeta& m = samples[static_cast<size_t>(decode_idx)];
        if (mapped_file.valid() &&
            (m.flags & kFlagUsesAssetUrl) != 0 &&
            m.storage_offset >= 0 &&
            m.storage_length > 0 &&
            static_cast<uint64_t>(m.storage_offset) + static_cast<uint64_t>(m.storage_length) <=
                mapped_file.size &&
            m.fmt_idx < format_descs.size() &&
            format_descs[m.fmt_idx] != nullptr) {
            CMSampleBufferRef direct = detail::create_mmap_sample_buffer(
                mapped_file.data + static_cast<size_t>(m.storage_offset),
                static_cast<size_t>(m.storage_length),
                format_descs[m.fmt_idx],
                m.pts,
                m.dts,
                m.duration);
            if (direct != nullptr) {
                return direct;
            }
        }

        // Fallback to AVSampleBufferGenerator (guarded for thread safety).
        std::lock_guard<std::mutex> lk(generator_mutex);
        @autoreleasepool {
            if (!seek_cursor_locked(decode_idx)) {
                return nullptr;
            }
            AVSampleBufferRequest* req = [[AVSampleBufferRequest alloc] initWithStartCursor:cursor];
            req.direction = AVSampleBufferRequestDirectionNone;
            req.mode = AVSampleBufferRequestModeImmediate;
            NSError* err = nil;
            CMSampleBufferRef sbuf = [generator createSampleBufferForRequest:req error:&err];
            if (!sbuf && err != nil) {
                set_error(std::string("AVSampleBufferGenerator failed: ") +
                          (err.localizedDescription ? err.localizedDescription.UTF8String
                                                    : "unknown error"));
            }
            return sbuf;
        }
    }

    bool is_skippable_nonref(SampleMeta& meta) {
        if (meta.nonref_cache != 0) {
            return meta.nonref_cache == 1;
        }
        // AV1 MP4 samples (superframes) can pack hidden reference frames together with a
        // disposable visible frame, causing MP4 sdtp / AVFoundation droppable flags to falsely
        // mark reference-carrying superframes as disposable. Never skip AV1 samples!
        if (is_av1) {
            meta.nonref_cache = 2;
            return false;
        }
        if ((meta.flags & (kFlagFullSync | kFlagPartialSync)) != 0) {
            meta.nonref_cache = 2;
            return false;
        }
        if ((meta.flags & kFlagDroppable) != 0) {
            meta.nonref_cache = 1;
            return true;
        }
        if ((meta.flags & kFlagIndicatesHasDep) != 0) {
            const bool skippable = ((meta.flags & kFlagHasDep) == 0);
            meta.nonref_cache = skippable ? 1 : 2;
            return skippable;
        }
        if ((is_h264 || is_hevc) &&
            (meta.flags & kFlagUsesAssetUrl) != 0 &&
            mapped_file.valid() &&
            meta.storage_offset >= 0 &&
            meta.storage_length > 0 &&
            static_cast<uint64_t>(meta.storage_offset) +
                    static_cast<uint64_t>(meta.storage_length) <=
                mapped_file.size) {
            const bool skippable = detail::inspect_mem_nal_is_nonref(
                mapped_file.data + static_cast<size_t>(meta.storage_offset),
                static_cast<size_t>(meta.storage_length),
                nal_length_size,
                is_h264,
                is_hevc);
            meta.nonref_cache = skippable ? 1 : 2;
            return skippable;
        }
        if (!is_h264 && !is_hevc) {
            meta.nonref_cache = 2;
        }
        return false;
    }

    // Lazily parse & cache HEVC slice header RPS metadata for sample `d` from mmap.
    const CachedHevcFrame& get_cached_hevc_frame(int64_t d) {
        if (hevc_cache.empty()) {
            hevc_cache.resize(samples.size());
        }
        CachedHevcFrame& entry = hevc_cache[static_cast<size_t>(d)];
        if (entry.state != 0) {
            return entry;
        }
        const SampleMeta& m = samples[static_cast<size_t>(d)];
        if (!mapped_file.valid() ||
            (m.flags & kFlagUsesAssetUrl) == 0 ||
            m.storage_offset < 0 ||
            m.storage_length <= 0 ||
            static_cast<uint64_t>(m.storage_offset) + static_cast<uint64_t>(m.storage_length) >
                mapped_file.size) {
            entry.state = 2;
            return entry;
        }
        detail::HevcSampleRps parsed{};
        if (!detail::parse_hevc_sample_rps(
                mapped_file.data + static_cast<size_t>(m.storage_offset),
                static_cast<size_t>(m.storage_length),
                nal_length_size,
                hevc_ps,
                parsed)) {
            entry.state = 2;
            return entry;
        }
        entry.is_idr = parsed.is_idr;
        entry.is_bla = parsed.is_bla;
        entry.is_cra = parsed.is_cra;
        entry.is_leading = parsed.is_leading;
        entry.is_sublayer_nonref = parsed.is_sublayer_nonref;
        entry.has_long_term = parsed.has_long_term;
        entry.has_inband_ps = parsed.has_inband_ps;
        entry.has_modified_inband_ps = parsed.has_modified_inband_ps;
        entry.temporal_id = parsed.temporal_id;
        entry.log2_max_poc_lsb = parsed.log2_max_poc_lsb;
        entry.poc_lsb = parsed.poc_lsb;
        entry.delta_pocs = std::move(parsed.rps.delta_poc);
        entry.state = 1;
        return entry;
    }

    // Build exact minimal ancestor decode list for an HEVC span using ITU-T H.265 RPS DAG.
    // Returns true iff every reference in the transitive closure resolves cleanly and strictly
    // AND ITU-T H.265 Section 8.3.1 POC derivation on the pruned keep_list is identical!
    bool plan_hevc_rps_span(DecodeSpan& span,
                            const std::vector<TargetDispatch>& targets,
                            bool all_targets_trailing) {
        if (!is_hevc || !hevc_ps.valid() || !mapped_file.valid() || span.resume_from_dpb) {
            return false;
        }
        const int64_t start = span.start_decode_idx;
        const int64_t end = span.end_decode_idx;
        if (end <= start) {
            span.keep_list = {start};
            span.used_rps_pruning = false;
            return true;
        }
        const size_t span_len = static_cast<size_t>(end - start + 1);
        const CMTime start_pts = samples[static_cast<size_t>(start)].pts;

        std::vector<int32_t> pocs(span_len, 0);
        std::vector<uint8_t> skipped_leading(span_len, 0);
        std::vector<std::pair<int32_t, int64_t>> poc_pairs;
        poc_pairs.reserve(span_len);

        int32_t prev_lsb = 0;
        int32_t prev_msb = 0;

        for (int64_t d = start; d <= end; ++d) {
            const size_t idx = static_cast<size_t>(d - start);
            const SampleMeta& meta = samples[static_cast<size_t>(d)];

            // Skip leading RASL/RADL pictures when starting fresh at a keyframe for trailing targets.
            if (all_targets_trailing && d > start &&
                CMTIME_IS_VALID(meta.pts) && CMTIME_IS_VALID(start_pts) &&
                CMTimeCompare(meta.pts, start_pts) < 0) {
                skipped_leading[idx] = 1;
                continue;
            }

            const CachedHevcFrame& hf = get_cached_hevc_frame(d);
            if (hf.state != 1 || hf.has_long_term || hf.has_modified_inband_ps) {
                return false;
            }
            const int32_t max_poc_lsb = 1 << hf.log2_max_poc_lsb;
            int32_t poc = 0;
            if (hf.is_idr) {
                poc = 0;
                prev_lsb = 0;
                prev_msb = 0;
            } else if (hf.is_bla || (d == start && hf.is_cra)) {
                // BLA or fresh start at CRA (NoRaslOutputFlag = 1): PicOrderCntMsb = 0.
                poc = hf.poc_lsb;
                prev_lsb = hf.poc_lsb;
                prev_msb = 0;
            } else {
                const int32_t lsb = hf.poc_lsb;
                int32_t msb = prev_msb;
                if (lsb < prev_lsb && (prev_lsb - lsb) >= (max_poc_lsb / 2)) {
                    msb = prev_msb + max_poc_lsb;
                } else if (lsb > prev_lsb && (lsb - prev_lsb) > (max_poc_lsb / 2)) {
                    msb = prev_msb - max_poc_lsb;
                }
                poc = msb + lsb;
                if (hf.temporal_id == 0 && !hf.is_sublayer_nonref && !hf.is_leading) {
                    prev_lsb = lsb;
                    prev_msb = msb;
                }
            }
            pocs[idx] = poc;
            poc_pairs.emplace_back(poc, d);
        }

        // Flat sorted POC -> decode_idx table (zero hash-node heap allocations).
        std::sort(poc_pairs.begin(), poc_pairs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 1u; i < poc_pairs.size(); ++i) {
            if (poc_pairs[i].first == poc_pairs[i - 1u].first) {
                // Duplicate POC within same span (e.g. mid-span IDR resetting POC to 0):
                // fall back cleanly rather than risking POC aliasing.
                return false;
            }
        }

        auto find_poc = [&](int32_t target_poc) -> int64_t {
            auto it = std::lower_bound(
                poc_pairs.begin(), poc_pairs.end(), target_poc,
                [](const std::pair<int32_t, int64_t>& elem, int32_t val) {
                    return elem.first < val;
                });
            if (it == poc_pairs.end() || it->first != target_poc) {
                return -1;
            }
            return it->second;
        };

        // Reverse BFS from all targets in this span over full RPS (both used=1 and used=0
        // for 100% strict DPB compliance).
        std::vector<uint8_t> needed(span_len, 0);
        std::vector<int64_t> bfs_q;
        bfs_q.reserve(span_len);
        needed[0] = 1;  // Always decode keyframe at span start.
        for (size_t ti : span.target_indices) {
            const int64_t td = targets[ti].decode_idx;
            if (td < start || td > end) return false;
            const size_t tidx = static_cast<size_t>(td - start);
            if (skipped_leading[tidx]) return false;
            if (!needed[tidx]) {
                needed[tidx] = 1;
                bfs_q.push_back(td);
            }
        }

        for (size_t head = 0; head < bfs_q.size(); ++head) {
            const int64_t cur = bfs_q[head];
            if (cur == start) continue;
            const size_t cidx = static_cast<size_t>(cur - start);
            const CachedHevcFrame& hf = hevc_cache[static_cast<size_t>(cur)];
            const int32_t cur_poc = pocs[cidx];
            for (int32_t dpoc : hf.delta_pocs) {
                const int32_t ref_poc = cur_poc + dpoc;
                const int64_t ref_d = find_poc(ref_poc);
                if (ref_d < start || ref_d >= cur) {
                    // Reference outside span or unexpected ordering: fall back conservatively.
                    return false;
                }
                const size_t ridx = static_cast<size_t>(ref_d - start);
                if (!needed[ridx]) {
                    needed[ridx] = 1;
                    bfs_q.push_back(ref_d);
                }
            }
        }

        span.keep_list.clear();
        span.keep_list.reserve(span_len);
        for (size_t idx = 0; idx < span_len; ++idx) {
            if (needed[idx]) {
                span.keep_list.push_back(start + static_cast<int64_t>(idx));
            }
        }

        // Verify ITU-T H.265 Section 8.3.1 POC derivation stability on the pruned keep_list!
        // Dropping intermediate tid==0 anchors can shift PicOrderCntMsb wraparound if gap >= MaxPocLsb/2.
        int32_t sim_lsb = 0;
        int32_t sim_msb = 0;
        for (int64_t d : span.keep_list) {
            const size_t idx = static_cast<size_t>(d - start);
            const CachedHevcFrame& hf = hevc_cache[static_cast<size_t>(d)];
            const int32_t max_poc_lsb = 1 << hf.log2_max_poc_lsb;
            int32_t sim_poc = 0;
            if (hf.is_idr) {
                sim_poc = 0;
                sim_lsb = 0;
                sim_msb = 0;
            } else if (hf.is_bla || (d == start && hf.is_cra)) {
                sim_poc = hf.poc_lsb;
                sim_lsb = hf.poc_lsb;
                sim_msb = 0;
            } else {
                const int32_t lsb = hf.poc_lsb;
                int32_t msb = sim_msb;
                if (lsb < sim_lsb && (sim_lsb - lsb) >= (max_poc_lsb / 2)) {
                    msb = sim_msb + max_poc_lsb;
                } else if (lsb > sim_lsb && (lsb - sim_lsb) > (max_poc_lsb / 2)) {
                    msb = sim_msb - max_poc_lsb;
                }
                sim_poc = msb + lsb;
                if (hf.temporal_id == 0 && !hf.is_sublayer_nonref && !hf.is_leading) {
                    sim_lsb = lsb;
                    sim_msb = msb;
                }
            }
            if (sim_poc != pocs[idx]) {
                // Pruned sequence would cause VideoToolbox to derive a different PicOrderCntVal!
                return false;
            }
        }

        span.used_rps_pruning = (span.keep_list.size() < span_len);
        return true;
    }

    // Plan minimal decode list for any span (HEVC RPS DAG or generic non-ref skip).
    void plan_span_keep_list(DecodeSpan& span,
                             const std::vector<TargetDispatch>& targets,
                             bool allow_skip,
                             bool allow_rps) {
        const int64_t kf_idx = span.span_start_keyframe_idx;
        const CMTime kf_pts = samples[static_cast<size_t>(kf_idx)].pts;
        const bool started_at_keyframe = !span.resume_from_dpb;
        const bool can_skip_leading =
            started_at_keyframe || (span.gop_keyframe_idx == span.span_start_keyframe_idx);
        bool all_targets_trailing = true;
        for (size_t ti : span.target_indices) {
            const CMTime t_pts = samples[static_cast<size_t>(targets[ti].decode_idx)].pts;
            if (CMTIME_IS_VALID(t_pts) && CMTIME_IS_VALID(kf_pts) &&
                CMTimeCompare(t_pts, kf_pts) < 0) {
                all_targets_trailing = false;
                break;
            }
        }

        bool planned = false;
        if (allow_skip && allow_rps && started_at_keyframe) {
            planned = plan_hevc_rps_span(span, targets, all_targets_trailing);
        }

        if (!planned) {
            span.used_rps_pruning = false;
            span.keep_list.clear();
            span.keep_list.reserve(static_cast<size_t>(span.end_decode_idx - span.start_decode_idx + 1));

            // Targets inside span.target_indices are already sorted in ascending decode_idx order.
            size_t t_cursor = 0;
            for (int64_t d = span.start_decode_idx; d <= span.end_decode_idx; ++d) {
                while (t_cursor < span.target_indices.size() &&
                       targets[span.target_indices[t_cursor]].decode_idx < d) {
                    ++t_cursor;
                }
                const bool is_target = (t_cursor < span.target_indices.size() &&
                                        targets[span.target_indices[t_cursor]].decode_idx == d);
                if (!is_target) {
                    SampleMeta& meta = samples[static_cast<size_t>(d)];
                    if (can_skip_leading && all_targets_trailing &&
                        d > kf_idx &&
                        CMTIME_IS_VALID(meta.pts) && CMTIME_IS_VALID(kf_pts) &&
                        CMTimeCompare(meta.pts, kf_pts) < 0) {
                        continue;
                    }
                    if (allow_skip && is_skippable_nonref(meta)) {
                        continue;
                    }
                }
                span.keep_list.push_back(d);
            }
        }

        uint64_t bytes = 0;
        for (int64_t d : span.keep_list) {
            const int64_t len = samples[static_cast<size_t>(d)].storage_length;
            if (len > 0) {
                bytes += static_cast<uint64_t>(len);
            }
        }
        span.est_bytes = bytes;
    }

    bool open(const std::string& path) {
        std::lock_guard<std::mutex> lock(decode_mutex);
        close_locked();
        clear_error();

        init_videotoolbox_once();
        if (!MetalProcessor::shared().init()) {
            set_error("Failed to initialize MetalProcessor");
            return false;
        }

        @autoreleasepool {
            NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
            if (!ns_path || ![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
                set_error("Video file not found: " + path);
                return false;
            }

            NSURL* url = [NSURL fileURLWithPath:ns_path];
            NSDictionary* opts = @{AVURLAssetPreferPreciseDurationAndTimingKey : @YES};
            AVURLAsset* new_asset = [AVURLAsset URLAssetWithURL:url options:opts];
            if (!new_asset) {
                set_error("Failed to open AVURLAsset: " + path);
                return false;
            }

            std::string track_err;
            AVAssetTrack* new_track = detail::load_first_video_track(new_asset, track_err);
            if (!new_track) {
                set_error(track_err);
                return false;
            }

            AVSampleCursor* first_cursor = [new_track makeSampleCursorAtFirstSampleInDecodeOrder];
            if (!first_cursor) {
                set_error("Failed to create AVSampleCursor for video track");
                return false;
            }

            // Collect track-level format descriptions (99.9% of files have exactly 1).
            NSArray* track_fds = new_track.formatDescriptions;
            const bool single_fmt_track = (track_fds != nil && track_fds.count == 1);
            std::vector<CMFormatDescriptionRef> new_fmts;
            if (single_fmt_track) {
                CMFormatDescriptionRef fd0 = (__bridge CMFormatDescriptionRef)track_fds[0];
                if (fd0 != nullptr) {
                    new_fmts.push_back(static_cast<CMFormatDescriptionRef>(CFRetain(fd0)));
                }
            }

            auto intern_fmt = [&](CMFormatDescriptionRef fd) -> uint16_t {
                if (!fd) return 0u;
                for (size_t i = 0; i < new_fmts.size(); ++i) {
                    if (CMFormatDescriptionEqual(new_fmts[i], fd)) {
                        return static_cast<uint16_t>(i);
                    }
                }
                new_fmts.push_back(static_cast<CMFormatDescriptionRef>(CFRetain(fd)));
                return static_cast<uint16_t>(new_fmts.size() - 1u);
            };

            // Single fast pass in decode order to build complete PTS/DTS + sync/GOP + storage table.
            std::vector<SampleMeta> table;
            table.reserve(256);

            AVSampleCursor* scan = [first_cursor copy];
            int64_t d_idx = 0;
            int64_t current_rap = 0;
            int64_t prev_rap = 0;
            CMTime current_rap_pts = kCMTimeInvalid;
            NSURL* last_chunk_url = nil;
            bool last_chunk_uses_asset = true;

            while (true) {
                @autoreleasepool {
                    for (int chunk = 0; chunk < 1024; ++chunk) {
                        SampleMeta m{};
                        m.decode_idx = d_idx;
                        m.pts = scan.presentationTimeStamp;
                        m.dts = scan.decodeTimeStamp;
                        m.duration = scan.currentSampleDuration;

                        AVSampleCursorSyncInfo sync_info = scan.currentSampleSyncInfo;
                        AVSampleCursorDependencyInfo dep_info = scan.currentSampleDependencyInfo;
                        AVSampleCursorStorageRange range = scan.currentSampleStorageRange;
                        NSURL* chunk_url = scan.currentChunkStorageURL;

                        m.storage_offset = range.offset;
                        m.storage_length = range.length;

                        if (single_fmt_track && !new_fmts.empty()) {
                            m.fmt_idx = 0u;
                        } else {
                            CMFormatDescriptionRef sfd = [scan copyCurrentSampleFormatDescription];
                            if (sfd != nullptr) {
                                m.fmt_idx = intern_fmt(sfd);
                                CFRelease(sfd);
                            }
                        }

                        uint8_t f = 0;
                        if (sync_info.sampleIsFullSync) f |= kFlagFullSync;
                        if (sync_info.sampleIsPartialSync &&
                            scan.samplesRequiredForDecoderRefresh == 0) {
                            f |= kFlagPartialSync;
                        }
                        if (sync_info.sampleIsDroppable) f |= kFlagDroppable;
                        if (dep_info.sampleIndicatesWhetherItHasDependentSamples) {
                            f |= kFlagIndicatesHasDep;
                            if (dep_info.sampleHasDependentSamples) {
                                f |= kFlagHasDep;
                            }
                        }
                        if (chunk_url == nil) {
                            f |= kFlagUsesAssetUrl;
                        } else if (chunk_url == last_chunk_url) {
                            if (last_chunk_uses_asset) {
                                f |= kFlagUsesAssetUrl;
                            }
                        } else {
                            last_chunk_url = chunk_url;
                            last_chunk_uses_asset = ([chunk_url isEqual:url] ||
                                                     [chunk_url.path isEqualToString:url.path]);
                            if (last_chunk_uses_asset) {
                                f |= kFlagUsesAssetUrl;
                            }
                        }

                        const bool is_rap =
                            (d_idx == 0) || ((f & (kFlagFullSync | kFlagPartialSync)) != 0);
                        if (is_rap) {
                            prev_rap = (d_idx == 0) ? 0 : current_rap;
                            current_rap = d_idx;
                            current_rap_pts = m.pts;
                            m.keyframe_decode_idx = d_idx;
                            m.prev_keyframe_decode_idx = prev_rap;
                        } else {
                            if (current_rap > 0 && CMTIME_IS_VALID(m.pts) &&
                                CMTIME_IS_VALID(current_rap_pts) &&
                                CMTimeCompare(m.pts, current_rap_pts) < 0) {
                                f |= kFlagLeadingPic;
                                m.keyframe_decode_idx = prev_rap;
                                m.prev_keyframe_decode_idx = prev_rap;
                            } else {
                                m.keyframe_decode_idx = current_rap;
                                m.prev_keyframe_decode_idx = prev_rap;
                            }
                        }

                        m.flags = f;
                        table.push_back(m);

                        if ([scan stepInDecodeOrderByCount:1] == 0) {
                            goto scan_done;
                        }
                        ++d_idx;
                    }
                }
            }
        scan_done:

            if (table.empty()) {
                for (auto fd : new_fmts) {
                    if (fd) CFRelease(fd);
                }
                set_error("Video track contains zero samples");
                return false;
            }

            const size_t n_samples = table.size();
            std::vector<int64_t> raw_pts_order(n_samples);
            std::iota(raw_pts_order.begin(), raw_pts_order.end(), int64_t{0});
            std::stable_sort(raw_pts_order.begin(), raw_pts_order.end(), [&](int64_t a, int64_t b) {
                return CMTimeCompare(table[static_cast<size_t>(a)].pts,
                                     table[static_cast<size_t>(b)].pts) < 0;
            });
            for (size_t p = 0; p < n_samples; ++p) {
                table[static_cast<size_t>(raw_pts_order[p])].pts_idx = static_cast<int64_t>(p);
            }

            // Build visible user-indexed timeline honoring MP4 edit lists (track.segments) while
            // retaining the full raw decode-order `table` so pre-edit reference frames decode cleanly.
            const double hint_fps = static_cast<double>(new_track.nominalFrameRate);
            std::vector<detail::VisibleFrameEntry> visible = detail::build_visible_frames(
                new_track,
                raw_pts_order,
                [&](int64_t d) {
                    const SampleMeta& s = table[static_cast<size_t>(d)];
                    return std::pair<CMTime, CMTime>{s.pts, s.duration};
                },
                hint_fps);

            std::vector<int64_t> pts_map;
            std::vector<std::pair<double, double>> visible_ts;
            pts_map.reserve(visible.size());
            visible_ts.reserve(visible.size());
            for (const auto& vf : visible) {
                pts_map.push_back(vf.decode_idx);
                visible_ts.emplace_back(vf.pts_sec, vf.end_sec);
            }

            detail::TrackFormatAnalysis analysis = detail::analyze_video_track(
                new_asset, new_track, static_cast<int64_t>(pts_map.size()));

            AVSampleBufferGenerator* new_gen =
                [[AVSampleBufferGenerator alloc] initWithAsset:new_asset timebase:NULL];
            if (!new_gen) {
                for (auto fd : new_fmts) {
                    if (fd) CFRelease(fd);
                }
                set_error("Failed to initialize AVSampleBufferGenerator");
                return false;
            }

            if (new_fmts.empty()) {
                CMFormatDescriptionRef initial_fmt =
                    [first_cursor copyCurrentSampleFormatDescription];
                if (initial_fmt != nullptr) {
                    new_fmts.push_back(initial_fmt);
                }
            }

            preferred_pixel_format = analysis.preferred_pixel_format;
            if (!new_fmts.empty()) {
                if (!ensure_vt_session(0u, new_fmts[0], 0u)) {
                    for (auto fd : new_fmts) {
                        if (fd) CFRelease(fd);
                    }
                    return false;
                }
            }

            // Parse HEVC SPS/PPS once for exact RPS dependency-graph pruning.
            hevc_ps = detail::HevcParamSets{};
            hevc_cache.clear();
            if (analysis.is_hevc && new_fmts.size() == 1u) {
                detail::parse_hevc_format_description(new_fmts[0], hevc_ps);
            }

            // Zero-copy mmap of media file (best-effort; falls back to AVSampleBufferGenerator).
            mapped_file.open(path);
            file_path = path;

            // Closed-GOP HEVC IDR_W_RADL optimization: leading pictures following an IDR are
            // strictly RADL (never depend on prior GOPs), so anchor them at the IDR itself!
            if (analysis.is_hevc && mapped_file.valid()) {
                int64_t cur_rap = 0;
                bool cur_rap_is_idr = false;
                for (size_t i = 0; i < table.size(); ++i) {
                    SampleMeta& m = table[i];
                    const bool is_rap =
                        (i == 0u) || ((m.flags & (kFlagFullSync | kFlagPartialSync)) != 0);
                    if (is_rap) {
                        cur_rap = static_cast<int64_t>(i);
                        cur_rap_is_idr =
                            ((m.flags & kFlagUsesAssetUrl) != 0 &&
                             m.storage_offset >= 0 &&
                             m.storage_length > 0 &&
                             static_cast<uint64_t>(m.storage_offset) +
                                     static_cast<uint64_t>(m.storage_length) <=
                                 mapped_file.size &&
                             detail::inspect_mem_hevc_is_idr(
                                 mapped_file.data + static_cast<size_t>(m.storage_offset),
                                 static_cast<size_t>(m.storage_length),
                                 analysis.nal_length_size));
                    } else if ((m.flags & kFlagLeadingPic) != 0 && cur_rap_is_idr) {
                        m.keyframe_decode_idx = cur_rap;
                    }
                }
            }

            asset = new_asset;
            track = new_track;
            generator = new_gen;
            cursor = first_cursor;
            cursor_decode_idx = 0;
            format_descs = std::move(new_fmts);
            explicit_ycbcr_matrix = analysis.explicit_ycbcr_matrix;
            explicit_color_primaries = analysis.explicit_color_primaries;
            explicit_transfer_function = analysis.explicit_transfer_function;
            is_h264 = analysis.is_h264;
            is_hevc = analysis.is_hevc;
            is_av1 = (analysis.codec_fourcc == kCMVideoCodecType_AV1);
            nal_length_size = analysis.nal_length_size;
            samples = std::move(table);
            pts_to_decode = std::move(pts_map);
            cached_frame_count.store(static_cast<int64_t>(pts_to_decode.size()),
                                     std::memory_order_release);
            {
                std::lock_guard<std::mutex> mlk(meta_mutex);
                info = analysis.info;
                info.frame_count = static_cast<int64_t>(pts_to_decode.size());
                frame_timestamps = std::move(visible_ts);
            }
            opened.store(true, std::memory_order_release);
            return true;
        }
    }

    // Executes one pre-planned span on worker `worker_idx` (using `vt_sessions[worker_idx]`).
    bool execute_span_on_worker(size_t worker_idx,
                                const DecodeSpan& span,
                                std::vector<TargetDispatch>& targets,
                                bool use_async,
                                bool allow_skip) {
        // Flush any stale synchronous DPB state before jumping to a fresh keyframe span on worker 0.
        if (worker_idx == 0u && !span.resume_from_dpb && dpb_valid &&
            vt_sessions[0] != nullptr) {
            VTDecompressionSessionWaitForAsynchronousFrames(vt_sessions[0]);
            dpb_valid = false;
            dpb_gop_keyframe = -1;
            dpb_last_decoded_idx = -1;
        }

        bool span_ok = true;
        size_t t_cursor = 0;
        const size_t n_targets = span.target_indices.size();

        @autoreleasepool {
            for (int64_t d : span.keep_list) {
                while (t_cursor < n_targets &&
                       targets[span.target_indices[t_cursor]].decode_idx < d) {
                    ++t_cursor;
                }
                const bool is_target = (t_cursor < n_targets &&
                                        targets[span.target_indices[t_cursor]].decode_idx == d);

                CMSampleBufferRef sbuf = create_sample_buffer_at(d);
                if (!sbuf) {
                    span_ok = false;
                    break;
                }

                // Fallback CMBlockBuffer NAL check for rare non-contiguous H.264/HEVC samples.
                SampleMeta& meta = samples[static_cast<size_t>(d)];
                if (!is_target && allow_skip && !span.used_rps_pruning &&
                    meta.nonref_cache == 0 && (is_h264 || is_hevc)) {
                    const bool skippable = inspect_samplebuffer_nal_is_nonref(
                        sbuf, nal_length_size, is_h264, is_hevc);
                    meta.nonref_cache = skippable ? 1 : 2;
                    if (skippable) {
                        CFRelease(sbuf);
                        continue;
                    }
                }

                const uint16_t fmt_idx = meta.fmt_idx;
                if (vt_sessions[worker_idx] == nullptr ||
                    vt_session_fmt_idx[worker_idx] != fmt_idx) {
                    CMFormatDescriptionRef sample_fmt = CMSampleBufferGetFormatDescription(sbuf);
                    if (sample_fmt != nullptr &&
                        !ensure_vt_session(worker_idx, sample_fmt, fmt_idx)) {
                        CFRelease(sbuf);
                        span_ok = false;
                        break;
                    }
                }

                VTDecodeFrameFlags decode_flags = 0;
                if (use_async) {
                    decode_flags |= kVTDecodeFrame_EnableAsynchronousDecompression;
                }
                void* refcon = nullptr;
                if (is_target) {
                    refcon = &targets[span.target_indices[t_cursor]];
                } else {
                    decode_flags |= kVTDecodeFrame_DoNotOutputFrame;
                }

                VTDecodeInfoFlags info_flags = 0;
                OSStatus st = VTDecompressionSessionDecodeFrame(
                    vt_sessions[worker_idx], sbuf, decode_flags, refcon, &info_flags);
                CFRelease(sbuf);

                if (st != noErr) {
                    set_error("VTDecompressionSessionDecodeFrame failed (decode_idx=" +
                              std::to_string(d) + ", OSStatus=" +
                              std::to_string(static_cast<int>(st)) + ")");
                    span_ok = false;
                    break;
                }
            }
        }

        auto check_all_delivered = [&]() noexcept -> bool {
            for (size_t ti : span.target_indices) {
                if (!targets[ti].delivered.load(std::memory_order_acquire)) {
                    return false;
                }
            }
            return true;
        };

        bool all_delivered = span_ok && check_all_delivered();

        // Always drain in-flight VT async callbacks before returning so stack pointers never dangle.
        if (vt_sessions[worker_idx] != nullptr && (!span_ok || use_async || !all_delivered)) {
            VTDecompressionSessionWaitForAsynchronousFrames(vt_sessions[worker_idx]);
            all_delivered = span_ok && check_all_delivered();
            if (worker_idx == 0u) {
                dpb_valid = false;
                dpb_gop_keyframe = -1;
                dpb_last_decoded_idx = -1;
            }
        } else if (worker_idx == 0u && span_ok && all_delivered && !span.used_rps_pruning) {
            dpb_valid = true;
            dpb_gop_keyframe = span.gop_keyframe_idx;
            dpb_last_decoded_idx = span.end_decode_idx;
        } else if (worker_idx == 0u) {
            dpb_valid = false;
            dpb_gop_keyframe = -1;
            dpb_last_decoded_idx = -1;
        }

        return span_ok && all_delivered;
    }

    BatchResult get_batch(const std::vector<int64_t>& raw_indices, const PreprocessConfig& cfg) {
        require_valid_preprocess_config(cfg);

        std::lock_guard<std::mutex> lock(decode_mutex);
        if (!opened.load(std::memory_order_acquire)) {
            throw std::runtime_error("RandomAccessDecoder is not opened");
        }

        const int64_t total_frames = static_cast<int64_t>(pts_to_decode.size());
        const size_t batch_size = raw_indices.size();

        const VideoInfo info_snap = get_info_snapshot();
        const bool track_swapped = (info_snap.rotation == 90 || info_snap.rotation == 270);
        const int32_t raw_w = track_swapped ? info_snap.height : info_snap.width;
        const int32_t raw_h = track_swapped ? info_snap.width : info_snap.height;
        const int32_t eff_rot = cfg.effective_rotation(info_snap.rotation);
        const bool eff_swapped = (eff_rot == 90 || eff_rot == 270);
        const int32_t oriented_w = eff_swapped ? raw_h : raw_w;
        const int32_t oriented_h = eff_swapped ? raw_w : raw_h;

        int32_t out_w = 0;
        int32_t out_h = 0;
        cfg.resolve_dimensions(oriented_w, oriented_h, out_w, out_h);
        if (out_w <= 0 || out_h <= 0 ||
            out_w > kMaxOutputDimension || out_h > kMaxOutputDimension) {
            const std::string msg =
                "Requested output dimensions (" + std::to_string(out_w) + "x" +
                std::to_string(out_h) + ") exceed maximum supported dimension (" +
                std::to_string(kMaxOutputDimension) + ")";
            set_error(msg);
            throw std::invalid_argument(msg);
        }

        PreprocessConfig resolved_cfg = cfg;
        resolved_cfg.width = out_w;
        resolved_cfg.height = out_h;
        resolved_cfg.rotation = eff_rot;

        if (batch_size == 0) {
            BatchResult empty_res;
            empty_res.desc = TensorDesc::make_batch(
                0, out_h, out_w, resolved_cfg.format, resolved_cfg.dtype, resolved_cfg.layout,
                Device::METAL);
            try {
                empty_res.buffer = DualGateBufferPool::shared().acquire(64);
            } catch (const std::exception& e) {
                set_error(e.what());
                throw;
            }
            return empty_res;
        }

        // Normalize negative Python indices, validate bounds, and sort+deduplicate by decode order
        // using a flat vector (zero std::map per-node heap allocations).
        std::vector<int64_t> resolved_indices(batch_size);
        std::vector<std::pair<int64_t, size_t>> decode_pairs;
        decode_pairs.reserve(batch_size);
        for (size_t out_pos = 0; out_pos < batch_size; ++out_pos) {
            int64_t idx = raw_indices[out_pos];
            if (idx < 0) {
                idx += total_frames;
            }
            if (idx < 0 || idx >= total_frames) {
                throw std::out_of_range(
                    "Frame index " + std::to_string(raw_indices[out_pos]) +
                    " out of range for video with " + std::to_string(total_frames) + " frames");
            }
            resolved_indices[out_pos] = idx;
            const int64_t d_idx = pts_to_decode[static_cast<size_t>(idx)];
            decode_pairs.emplace_back(d_idx, out_pos);
        }
        std::sort(decode_pairs.begin(), decode_pairs.end(),
                  [](const auto& a, const auto& b) {
                      return a.first < b.first || (a.first == b.first && a.second < b.second);
                  });

        size_t frame_elems = 0;
        size_t total_bytes = 0;
        if (!resolved_cfg.try_frame_elements(out_w, out_h, frame_elems) ||
            !resolved_cfg.try_batch_bytes(batch_size, out_w, out_h, total_bytes)) {
            const std::string msg = "Requested batch byte size overflows size_t";
            set_error(msg);
            throw std::runtime_error(msg);
        }

        std::shared_ptr<BufferSlot> batch_slot;
        try {
            batch_slot = DualGateBufferPool::shared().acquire(total_bytes);
        } catch (const std::exception& e) {
            set_error(e.what());
            throw;
        }
        if (!batch_slot) {
            const std::string msg = "Failed to acquire contiguous batch BufferSlot";
            set_error(msg);
            throw std::runtime_error(msg);
        }

        BatchDecodeContext ctx;
        ctx.batch_slot = batch_slot;
        ctx.resolved_cfg = resolved_cfg;
        ctx.frame_elems = frame_elems;
        ctx.explicit_ycbcr_matrix = explicit_ycbcr_matrix;
        ctx.explicit_color_primaries = explicit_color_primaries;
        ctx.explicit_transfer_function = explicit_transfer_function;
        ctx.tickets.reserve(batch_size);

        // Count unique decode_idx values so TargetDispatch storage never reallocates.
        size_t unique_targets = 0;
        for (size_t i = 0; i < decode_pairs.size(); ++i) {
            if (i == 0 || decode_pairs[i].first != decode_pairs[i - 1].first) {
                ++unique_targets;
            }
        }
        std::vector<TargetDispatch> targets(unique_targets);
        {
            size_t ti = 0;
            for (size_t i = 0; i < decode_pairs.size();) {
                const int64_t d = decode_pairs[i].first;
                targets[ti].ctx = &ctx;
                targets[ti].decode_idx = d;
                targets[ti].delivered.store(false, std::memory_order_relaxed);
                while (i < decode_pairs.size() && decode_pairs[i].first == d) {
                    targets[ti].out_positions.push_back(decode_pairs[i].second);
                    ++i;
                }
                ++ti;
            }
        }

        // Group sorted decode-order targets into strictly disjoint GOP spans.
        // Merging backward when k <= prior.end_decode_idx guarantees zero overlap even for
        // Open-GOP CRA + leading RASL pairs (eliminates duplicate decode and parallel races).
        std::vector<DecodeSpan> spans;
        spans.reserve(targets.size());
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            const int64_t d = targets[ti].decode_idx;
            const int64_t k = samples[static_cast<size_t>(d)].keyframe_decode_idx;

            if (!spans.empty() &&
                (k <= spans.back().end_decode_idx || k == spans.back().gop_keyframe_idx)) {
                size_t first_overlap = spans.size() - 1u;
                while (first_overlap > 0u &&
                       (k <= spans[first_overlap - 1u].end_decode_idx ||
                        k == spans[first_overlap - 1u].gop_keyframe_idx)) {
                    --first_overlap;
                }
                DecodeSpan& merged = spans[first_overlap];
                merged.start_decode_idx = std::min(merged.start_decode_idx, k);
                merged.span_start_keyframe_idx = std::min(merged.span_start_keyframe_idx, k);
                merged.end_decode_idx = std::max(merged.end_decode_idx, d);
                for (size_t j = first_overlap + 1u; j < spans.size(); ++j) {
                    merged.start_decode_idx =
                        std::min(merged.start_decode_idx, spans[j].start_decode_idx);
                    merged.span_start_keyframe_idx =
                        std::min(merged.span_start_keyframe_idx, spans[j].span_start_keyframe_idx);
                    merged.end_decode_idx =
                        std::max(merged.end_decode_idx, spans[j].end_decode_idx);
                    merged.target_indices.insert(merged.target_indices.end(),
                                                 spans[j].target_indices.begin(),
                                                 spans[j].target_indices.end());
                }
                spans.resize(first_overlap + 1u);
                merged.gop_keyframe_idx = k;
                merged.target_indices.push_back(ti);
            } else {
                DecodeSpan sp;
                sp.start_decode_idx = k;
                sp.end_decode_idx = d;
                sp.span_start_keyframe_idx = k;
                sp.gop_keyframe_idx = k;
                sp.resume_from_dpb = false;
                sp.target_indices.push_back(ti);
                spans.push_back(std::move(sp));
            }
        }

        // Cross-call intra-GOP resume when the first span continues directly after worker 0's intact DPB.
        if (!spans.empty() && dpb_valid &&
            spans[0].gop_keyframe_idx == dpb_gop_keyframe &&
            spans[0].start_decode_idx <= dpb_last_decoded_idx &&
            targets[spans[0].target_indices[0]].decode_idx > dpb_last_decoded_idx) {
            spans[0].start_decode_idx = dpb_last_decoded_idx + 1;
            spans[0].resume_from_dpb = true;
        }

        auto drain_enqueued_tickets = [&]() -> std::string {
            auto& proc = MetalProcessor::shared();
            std::vector<uint64_t> pending;
            {
                std::lock_guard<std::mutex> ctx_lock(ctx.mutex);
                pending.swap(ctx.tickets);
            }
            std::string first_gpu_err;
            for (uint64_t t : pending) {
                if (t != 0) {
                    std::string err;
                    if (!proc.wait_ticket(t, &err) && first_gpu_err.empty()) {
                        first_gpu_err = err.empty()
                                            ? "Metal command buffer execution failed"
                                            : err;
                    }
                }
            }
            return first_gpu_err;
        };

        // Execute GOP spans (parallel multi-session for >= 2 spans, single-session for 1 span).
        if (spans.size() == 1u) {
            DecodeSpan& sp = spans[0];
            const bool tiny_single_step =
                (sp.target_indices.size() == 1u &&
                 (sp.end_decode_idx - sp.start_decode_idx) <= 8);
            const bool use_async = !tiny_single_step;
            // Disable RPS pruning on tiny single steps so synchronous DPB stays intact for sequential vr[i].
            plan_span_keep_list(sp, targets, /*allow_skip=*/true, /*allow_rps=*/!tiny_single_step);

            if (!execute_span_on_worker(0u, sp, targets, use_async, /*allow_skip=*/true)) {
                const size_t full_len =
                    static_cast<size_t>(sp.end_decode_idx - sp.start_decode_idx + 1);
                if (sp.resume_from_dpb || sp.used_rps_pruning || sp.keep_list.size() < full_len) {
                    if (vt_sessions[0] != nullptr) {
                        VTDecompressionSessionWaitForAsynchronousFrames(vt_sessions[0]);
                    }
                    dpb_valid = false;
                    {
                        std::lock_guard<std::mutex> ctx_lock(ctx.mutex);
                        ctx.first_error = noErr;
                        ctx.error_msg.clear();
                    }
                    DecodeSpan retry_sp = sp;
                    retry_sp.start_decode_idx = sp.span_start_keyframe_idx;
                    retry_sp.resume_from_dpb = false;
                    plan_span_keep_list(retry_sp, targets, /*allow_skip=*/false, /*allow_rps=*/false);
                    if (!execute_span_on_worker(
                            0u, retry_sp, targets, /*use_async=*/true, /*allow_skip=*/false)) {
                        (void)drain_enqueued_tickets();
                        const std::string err = get_error();
                        throw std::runtime_error(err.empty() ? "Batch decode failed" : err);
                    }
                } else {
                    (void)drain_enqueued_tickets();
                    const std::string err = get_error();
                    throw std::runtime_error(err.empty() ? "Batch decode failed" : err);
                }
            }
        } else {
            // Multi-GOP batch: flush worker 0's synchronous DPB state, pre-plan every span
            // (HEVC RPS DAG pruning + byte-cost estimation), and execute in parallel via LPT!
            if (dpb_valid && vt_sessions[0] != nullptr) {
                VTDecompressionSessionWaitForAsynchronousFrames(vt_sessions[0]);
                dpb_valid = false;
                dpb_gop_keyframe = -1;
                dpb_last_decoded_idx = -1;
            }

            // Ensure span 0 starts cleanly from keyframe when running multi-span parallel.
            if (spans[0].resume_from_dpb) {
                spans[0].start_decode_idx = spans[0].span_start_keyframe_idx;
                spans[0].resume_from_dpb = false;
            }

            for (auto& sp : spans) {
                plan_span_keep_list(sp, targets, /*allow_skip=*/true, /*allow_rps=*/true);
            }

            // Longest Processing Time (LPT) order by estimated compressed bytes.
            std::vector<size_t> order(spans.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return spans[a].est_bytes > spans[b].est_bytes;
            });

            // Scale active worker sessions to Apple Silicon Media Engine count:
            // 4 on Base/Pro (1 ME, avoids ME context thrashing), 6 on Max (2 ME), 8 on Ultra (4 ME).
            const size_t num_workers = std::min<size_t>(spans.size(), hw_parallel_sessions());
            std::atomic<size_t> next_job{0};
            std::vector<uint8_t> span_failed(spans.size(), 0);

            try {
                run_parallel_workers(num_workers, [&](size_t worker_idx) {
                    while (true) {
                        const size_t job = next_job.fetch_add(1u, std::memory_order_relaxed);
                        if (job >= order.size()) {
                            break;
                        }
                        const size_t si = order[job];
                        if (!execute_span_on_worker(
                                worker_idx, spans[si], targets, /*use_async=*/true, /*allow_skip=*/true)) {
                            span_failed[si] = 1;
                        }
                    }
                });
            } catch (...) {
                (void)drain_enqueued_tickets();
                throw;
            }

            // Retry any span that failed (e.g., aggressive RPS or transient error) cleanly on worker 0.
            for (size_t si = 0; si < spans.size(); ++si) {
                if (!span_failed[si]) continue;
                {
                    std::lock_guard<std::mutex> ctx_lock(ctx.mutex);
                    ctx.first_error = noErr;
                    ctx.error_msg.clear();
                }
                DecodeSpan retry_sp = spans[si];
                retry_sp.start_decode_idx = retry_sp.span_start_keyframe_idx;
                retry_sp.resume_from_dpb = false;
                plan_span_keep_list(retry_sp, targets, /*allow_skip=*/false, /*allow_rps=*/false);
                if (!execute_span_on_worker(
                        0u, retry_sp, targets, /*use_async=*/true, /*allow_skip=*/false)) {
                    (void)drain_enqueued_tickets();
                    const std::string err = get_error();
                    throw std::runtime_error(err.empty() ? "Batch decode failed" : err);
                }
            }
        }

        // Defensive recovery: if any target frame was not delivered (e.g., unusual open-GOP
        // dependency chain), retry cleanly from the preceding keyframe without skipping.
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            if (!targets[ti].delivered.load(std::memory_order_acquire)) {
                const int64_t d = targets[ti].decode_idx;
                const SampleMeta& m = samples[static_cast<size_t>(d)];
                DecodeSpan fallback_sp;
                fallback_sp.start_decode_idx = m.prev_keyframe_decode_idx;
                fallback_sp.end_decode_idx = d;
                fallback_sp.span_start_keyframe_idx = m.prev_keyframe_decode_idx;
                fallback_sp.gop_keyframe_idx = m.prev_keyframe_decode_idx;
                fallback_sp.resume_from_dpb = false;
                fallback_sp.target_indices.push_back(ti);
                plan_span_keep_list(fallback_sp, targets, /*allow_skip=*/false, /*allow_rps=*/false);

                if (vt_sessions[0] != nullptr) {
                    VTDecompressionSessionWaitForAsynchronousFrames(vt_sessions[0]);
                }
                dpb_valid = false;
                {
                    std::lock_guard<std::mutex> ctx_lock(ctx.mutex);
                    ctx.first_error = noErr;
                    ctx.error_msg.clear();
                }

                if (!execute_span_on_worker(
                        0u, fallback_sp, targets, /*use_async=*/true, /*allow_skip=*/false) ||
                    !targets[ti].delivered.load(std::memory_order_acquire)) {
                    (void)drain_enqueued_tickets();
                    const std::string msg = "Failed to decode frame at decode_idx=" + std::to_string(d);
                    set_error(msg);
                    throw std::runtime_error(msg);
                }
            }
        }

        // Wait for all enqueued Metal compute passes writing into batch_slot to finish.
        const std::string gpu_err = drain_enqueued_tickets();

        OSStatus callback_err = noErr;
        std::string callback_err_msg;
        {
            std::lock_guard<std::mutex> ctx_lock(ctx.mutex);
            callback_err = ctx.first_error;
            callback_err_msg = ctx.error_msg;
        }

        if (callback_err != noErr) {
            const std::string msg =
                !callback_err_msg.empty()
                    ? callback_err_msg
                    : ("VideoToolbox / Metal error during get_batch (code=" +
                       std::to_string(static_cast<int>(callback_err)) + ")");
            set_error(msg);
            throw std::runtime_error(msg);
        }

        if (!gpu_err.empty()) {
            set_error(gpu_err);
            throw std::runtime_error(gpu_err);
        }

        BatchResult result;
        result.buffer = std::move(batch_slot);
        result.desc = TensorDesc::make_batch(
            static_cast<int64_t>(batch_size),
            out_h,
            out_w,
            resolved_cfg.format,
            resolved_cfg.dtype,
            resolved_cfg.layout,
            Device::METAL);
        result.indices = std::move(resolved_indices);
        return result;
    }

    void close_locked() {
        opened.store(false, std::memory_order_release);
        cached_frame_count.store(0, std::memory_order_release);
        stop_worker_pool();
        destroy_all_vt_sessions();
        // Unmap file ONLY AFTER all VT sessions have waited & invalidated!
        mapped_file.close();
        file_path.clear();
        for (auto fd : format_descs) {
            if (fd != nullptr) {
                CFRelease(fd);
            }
        }
        format_descs.clear();
        hevc_ps = detail::HevcParamSets{};
        hevc_cache.clear();
        @autoreleasepool {
            cursor = nil;
            generator = nil;
            track = nil;
            asset = nil;
        }
        cursor_decode_idx = 0;
        samples.clear();
        pts_to_decode.clear();
        {
            std::lock_guard<std::mutex> mlk(meta_mutex);
            frame_timestamps.clear();
            info = VideoInfo{};
        }
    }

    std::pair<double, double> get_frame_timestamp(int64_t raw_index) {
        std::lock_guard<std::mutex> mlk(meta_mutex);
        if (!opened.load(std::memory_order_acquire)) {
            throw std::runtime_error("RandomAccessDecoder is not opened");
        }
        const int64_t total = static_cast<int64_t>(frame_timestamps.size());
        int64_t idx = raw_index;
        if (idx < 0) {
            idx += total;
        }
        if (idx < 0 || idx >= total) {
            throw std::out_of_range(
                "Frame index " + std::to_string(raw_index) +
                " out of range for video with " + std::to_string(total) + " frames");
        }
        return frame_timestamps[static_cast<size_t>(idx)];
    }

    std::vector<std::pair<double, double>> get_frame_timestamps(
        const std::vector<int64_t>& raw_indices) {
        std::lock_guard<std::mutex> mlk(meta_mutex);
        if (!opened.load(std::memory_order_acquire)) {
            throw std::runtime_error("RandomAccessDecoder is not opened");
        }
        const int64_t total = static_cast<int64_t>(frame_timestamps.size());
        std::vector<std::pair<double, double>> out;
        out.reserve(raw_indices.size());
        for (int64_t raw_index : raw_indices) {
            int64_t idx = raw_index;
            if (idx < 0) {
                idx += total;
            }
            if (idx < 0 || idx >= total) {
                throw std::out_of_range(
                    "Frame index " + std::to_string(raw_index) +
                    " out of range for video with " + std::to_string(total) + " frames");
            }
            out.push_back(frame_timestamps[static_cast<size_t>(idx)]);
        }
        return out;
    }

    void close() {
        std::lock_guard<std::mutex> lock(decode_mutex);
        close_locked();
    }
};

RandomAccessDecoder::RandomAccessDecoder() : impl_(std::make_unique<Impl>()) {}
RandomAccessDecoder::~RandomAccessDecoder() = default;
RandomAccessDecoder::RandomAccessDecoder(RandomAccessDecoder&&) noexcept = default;
RandomAccessDecoder& RandomAccessDecoder::operator=(RandomAccessDecoder&&) noexcept = default;

bool RandomAccessDecoder::open(const std::string& path) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->open(path);
}

VideoInfo RandomAccessDecoder::info() const {
    return impl_ ? impl_->get_info_snapshot() : VideoInfo{};
}

int64_t RandomAccessDecoder::frame_count() const noexcept {
    return impl_ ? impl_->cached_frame_count.load(std::memory_order_acquire) : 0;
}

std::pair<double, double> RandomAccessDecoder::frame_timestamp(int64_t index) const {
    if (!impl_) {
        throw std::runtime_error("RandomAccessDecoder is not opened");
    }
    return impl_->get_frame_timestamp(index);
}

std::vector<std::pair<double, double>> RandomAccessDecoder::frame_timestamps(
    const std::vector<int64_t>& indices) const {
    if (!impl_) {
        throw std::runtime_error("RandomAccessDecoder is not opened");
    }
    return impl_->get_frame_timestamps(indices);
}

BatchResult RandomAccessDecoder::get_batch(const std::vector<int64_t>& indices,
                                           const PreprocessConfig& cfg) {
    if (!impl_) {
        throw std::runtime_error("RandomAccessDecoder is not opened");
    }
    return impl_->get_batch(indices, cfg);
}

void RandomAccessDecoder::close() {
    if (impl_) {
        impl_->close();
    }
}

bool RandomAccessDecoder::is_opened() const noexcept {
    return impl_ && impl_->opened.load(std::memory_order_acquire);
}

std::string RandomAccessDecoder::last_error() const {
    return impl_ ? impl_->get_error() : std::string{};
}

}  // namespace metalcv
