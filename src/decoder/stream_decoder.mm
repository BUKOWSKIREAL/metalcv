#import <AVFoundation/AVFoundation.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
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

constexpr size_t kStreamRingSize = 256u;
constexpr size_t kStreamRingMask = kStreamRingSize - 1u;

enum StreamSampleFlags : uint8_t {
    kStreamFlagFullSync = 1u << 0,
    kStreamFlagPartialSync = 1u << 1,
    kStreamFlagUsesAssetUrl = 1u << 2,
};

struct StreamSampleMeta {
    int64_t decode_idx = 0;
    int64_t pts_idx = 0;
    CMTime pts = kCMTimeInvalid;
    CMTime dts = kCMTimeInvalid;
    CMTime duration = kCMTimeInvalid;
    int64_t storage_offset = -1;
    int64_t storage_length = 0;
    uint16_t fmt_idx = 0;
    uint8_t flags = 0;
};

struct GopFeedStep {
    int64_t decode_idx = 0;
    int64_t output_pts_idx = -1;  // >= 0 means output this frame; < 0 means DoNotOutputFrame
};

struct StreamGopTask {
    int64_t start_decode_idx = 0;
    int64_t min_pts = 0;
    int64_t max_pts = 0;
    std::vector<GopFeedStep> steps;
};

enum class RingSlotState : uint8_t {
    Empty = 0,
    StagedPB = 1,
    InMetal = 2,
    Dispatching = 3,
};

struct StreamRingSlot {
    RingSlotState state = RingSlotState::Empty;
    int64_t pts_idx = -1;
    CVPixelBufferRef pb = nullptr;
    std::shared_ptr<BufferSlot> buffer;
    TensorDesc desc;
    uint64_t ticket = 0;
};

struct PrefetchedFrame {
    std::shared_ptr<BufferSlot> slot;
    TensorDesc desc;
    uint64_t ticket = 0;
};

const VideoInfo& empty_video_info() {
    static const VideoInfo kEmpty{};
    return kEmpty;
}

const PreprocessConfig& empty_config() {
    static const PreprocessConfig kEmpty{};
    return kEmpty;
}

const std::string& empty_string() {
    static const std::string kEmpty{};
    return kEmpty;
}

size_t detect_hardware_stream_workers() noexcept {
    const size_t engines = detail::detect_hardware_media_engines();
    if (engines >= 4u) return 6u;
    if (engines >= 2u) return 4u;
    return 2u;
}

bool track_has_simple_untrimmed_edits(AVAssetTrack* track,
                                      CMTime first_pts,
                                      CMTime first_dur,
                                      CMTime last_pts,
                                      CMTime last_dur) {
    NSArray<AVAssetTrackSegment*>* segs = track.segments;
    if (!segs || segs.count == 0) {
        return true;
    }
    int non_empty = 0;
    AVAssetTrackSegment* only_seg = nil;
    for (AVAssetTrackSegment* seg in segs) {
        if (!seg.empty) {
            ++non_empty;
            only_seg = seg;
        }
    }
    // Reject all-empty edited tracks or multi-segment edit lists.
    if (non_empty != 1) {
        return false;
    }
    CMTimeRange src = only_seg.timeMapping.source;
    CMTimeRange dst = only_seg.timeMapping.target;
    if (CMTIMERANGE_IS_INVALID(src) || CMTIMERANGE_IS_INVALID(dst)) {
        return true;
    }
    if (!CMTIME_IS_NUMERIC(src.start) || !CMTIME_IS_NUMERIC(src.duration) ||
        !CMTIME_IS_NUMERIC(dst.duration)) {
        return true;
    }
    // Reject leading empty edit segments (non-zero target start delay).
    if (CMTIME_IS_NUMERIC(dst.start) && CMTimeGetSeconds(dst.start) > 1e-3) {
        return false;
    }
    const double src_start = CMTimeGetSeconds(src.start);
    const double src_dur = CMTimeGetSeconds(src.duration);
    const double dst_dur = CMTimeGetSeconds(dst.duration);
    if (src_dur <= 0.0 || dst_dur <= 0.0) {
        return false;
    }
    // Reject time-scaled (slow-mo / speed-ramped) edits (>0.1% rate drift).
    if (std::fabs(src_dur - dst_dur) > std::max(1e-3, src_dur * 1e-3)) {
        return false;
    }
    // Reject edits that trim even a single frame at the start.
    if (CMTIME_IS_NUMERIC(first_pts)) {
        const double f_sec = CMTimeGetSeconds(first_pts);
        const double f_dur = (CMTIME_IS_NUMERIC(first_dur) && CMTimeGetSeconds(first_dur) > 0.0)
                                 ? CMTimeGetSeconds(first_dur)
                                 : 0.0;
        const double start_tol = (f_dur > 0.0) ? std::min(1e-2, 0.25 * f_dur) : 1e-3;
        if (src_start > f_sec + start_tol) {
            return false;
        }
    }
    // Reject edits that trim even a single frame at the end (compare against last_pts + last_dur).
    if (CMTIME_IS_NUMERIC(last_pts)) {
        const double l_sec = CMTimeGetSeconds(last_pts);
        const double l_dur = (CMTIME_IS_NUMERIC(last_dur) && CMTimeGetSeconds(last_dur) > 0.0)
                                 ? CMTimeGetSeconds(last_dur)
                                 : 0.0;
        const double last_end = l_sec + l_dur;
        const double end_tol = (l_dur > 0.0) ? std::min(1e-2, 0.40 * l_dur) : 1e-3;
        if (src_start + src_dur < last_end - end_tol) {
            return false;
        }
    }
    return true;
}

bool sample_overlaps_edit_source(CMTime pts,
                                 CMTime dur,
                                 CMTime src_start,
                                 CMTime src_end) noexcept {
    if (!CMTIME_IS_NUMERIC(pts) || !CMTIME_IS_NUMERIC(src_start) || !CMTIME_IS_NUMERIC(src_end)) {
        return true;
    }
    const double p = CMTimeGetSeconds(pts);
    const double d = (CMTIME_IS_NUMERIC(dur) && CMTimeGetSeconds(dur) > 0.0)
                         ? CMTimeGetSeconds(dur)
                         : 0.0;
    const double s0 = CMTimeGetSeconds(src_start);
    const double s1 = CMTimeGetSeconds(src_end);
    constexpr double kEps = 1e-4;
    if (p >= s1 - kEps) {
        return false;
    }
    if (d > 0.0) {
        return (p + d) > (s0 + kEps);
    }
    return p >= (s0 - kEps);
}

AVSampleCursor* find_first_sample_in_edit_source(AVAssetTrack* track,
                                                 CMTime src_start,
                                                 CMTime src_end) {
    AVSampleCursor* cur = [track makeSampleCursorWithPresentationTimeStamp:src_start];
    if (cur == nil) {
        cur = [track makeSampleCursorAtFirstSampleInDecodeOrder];
        if (cur == nil) {
            return nil;
        }
        [cur stepInPresentationOrderByCount:-1000000000LL];
    }
    const double s0 = CMTimeGetSeconds(src_start);
    const double s1 = CMTimeGetSeconds(src_end);
    // Step back if cursor landed strictly after src_start so we don't miss an overlapping sample.
    while (CMTIME_IS_NUMERIC(cur.presentationTimeStamp) &&
           CMTimeGetSeconds(cur.presentationTimeStamp) > s0) {
        if ([cur stepInPresentationOrderByCount:-1] == 0) {
            break;
        }
    }
    // Advance past any samples strictly before src_start.
    while (!sample_overlaps_edit_source(
               cur.presentationTimeStamp, cur.currentSampleDuration, src_start, src_end)) {
        if (CMTIME_IS_NUMERIC(cur.presentationTimeStamp) &&
            CMTimeGetSeconds(cur.presentationTimeStamp) >= s1 - 1e-4) {
            return nil;
        }
        if ([cur stepInPresentationOrderByCount:1] == 0) {
            return nil;
        }
    }
    return cur;
}

int64_t count_edited_track_frames(AVAssetTrack* track) {
    if (!track) {
        return 0;
    }
    AVSampleCursor* first_cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (first_cursor == nil) {
        return 0;
    }
    const int64_t total_raw = [first_cursor stepInDecodeOrderByCount:1000000000LL] + 1;
    NSArray<AVAssetTrackSegment*>* segs = track.segments;
    if (!segs || segs.count == 0) {
        return total_raw;
    }

    int non_empty = 0;
    AVAssetTrackSegment* only_seg = nil;
    for (AVAssetTrackSegment* seg in segs) {
        if (!seg.empty) {
            ++non_empty;
            only_seg = seg;
        }
    }
    if (non_empty == 0) {
        return 0;
    }

    if (non_empty == 1) {
        CMTimeRange src = only_seg.timeMapping.source;
        if (CMTIMERANGE_IS_INVALID(src) || !CMTIME_IS_NUMERIC(src.start) ||
            !CMTIME_IS_NUMERIC(src.duration)) {
            return total_raw;
        }
        const CMTime src_end = CMTimeAdd(src.start, src.duration);
        const double s1 = CMTimeGetSeconds(src_end);

        // O(trimmed_frames) head + tail trim count.
        AVSampleCursor* head = [track makeSampleCursorAtFirstSampleInDecodeOrder];
        [head stepInPresentationOrderByCount:-1000000000LL];
        int64_t trimmed_head = 0;
        while (trimmed_head < total_raw &&
               !sample_overlaps_edit_source(
                   head.presentationTimeStamp, head.currentSampleDuration, src.start, src_end)) {
            if (CMTIME_IS_NUMERIC(head.presentationTimeStamp) &&
                CMTimeGetSeconds(head.presentationTimeStamp) >= s1 - 1e-4) {
                return 0;
            }
            ++trimmed_head;
            if ([head stepInPresentationOrderByCount:1] == 0) {
                return 0;
            }
        }

        AVSampleCursor* tail = [track makeSampleCursorAtFirstSampleInDecodeOrder];
        [tail stepInPresentationOrderByCount:1000000000LL];
        int64_t trimmed_tail = 0;
        while (trimmed_head + trimmed_tail < total_raw &&
               !sample_overlaps_edit_source(
                   tail.presentationTimeStamp, tail.currentSampleDuration, src.start, src_end)) {
            ++trimmed_tail;
            if ([tail stepInPresentationOrderByCount:-1] == 0) {
                break;
            }
        }
        return std::max<int64_t>(0, total_raw - trimmed_head - trimmed_tail);
    }

    // Multi-segment edit list: sum included samples across non-empty segments.
    int64_t total_edited = 0;
    for (AVAssetTrackSegment* seg in segs) {
        if (seg.empty) continue;
        CMTimeRange src = seg.timeMapping.source;
        if (CMTIMERANGE_IS_INVALID(src) || !CMTIME_IS_NUMERIC(src.start) ||
            !CMTIME_IS_NUMERIC(src.duration)) {
            continue;
        }
        const CMTime src_end = CMTimeAdd(src.start, src.duration);
        AVSampleCursor* cur = find_first_sample_in_edit_source(track, src.start, src_end);
        while (cur != nil &&
               sample_overlaps_edit_source(
                   cur.presentationTimeStamp, cur.currentSampleDuration, src.start, src_end)) {
            ++total_edited;
            if ([cur stepInPresentationOrderByCount:1] == 0) {
                break;
            }
        }
    }
    return total_edited;
}

bool locate_edited_frame_times(AVAssetTrack* track,
                               int64_t frame_idx,
                               CMTime& out_keyframe_track_time,
                               CMTime& out_target_track_time) {
    NSArray<AVAssetTrackSegment*>* segs = track.segments;
    AVSampleCursor* target_cursor = nil;
    CMTimeRange seg_src = kCMTimeRangeInvalid;
    CMTimeRange seg_dst = kCMTimeRangeInvalid;
    bool has_seg_mapping = false;

    if (!segs || segs.count == 0) {
        AVSampleCursor* cur = [track makeSampleCursorAtFirstSampleInDecodeOrder];
        if (cur == nil) {
            return false;
        }
        [cur stepInPresentationOrderByCount:-1000000000LL];
        if ([cur stepInPresentationOrderByCount:frame_idx] < frame_idx) {
            return false;
        }
        target_cursor = cur;
    } else {
        int non_empty = 0;
        AVAssetTrackSegment* only_seg = nil;
        for (AVAssetTrackSegment* seg in segs) {
            if (!seg.empty) {
                ++non_empty;
                only_seg = seg;
            }
        }
        if (non_empty == 0) {
            return false;
        }
        if (non_empty == 1) {
            seg_src = only_seg.timeMapping.source;
            seg_dst = only_seg.timeMapping.target;
            if (CMTIMERANGE_IS_INVALID(seg_src) || !CMTIME_IS_NUMERIC(seg_src.start) ||
                !CMTIME_IS_NUMERIC(seg_src.duration)) {
                AVSampleCursor* cur = [track makeSampleCursorAtFirstSampleInDecodeOrder];
                if (cur == nil) return false;
                [cur stepInPresentationOrderByCount:-1000000000LL];
                if ([cur stepInPresentationOrderByCount:frame_idx] < frame_idx) return false;
                target_cursor = cur;
            } else {
                const CMTime src_end = CMTimeAdd(seg_src.start, seg_src.duration);
                AVSampleCursor* cur = find_first_sample_in_edit_source(track, seg_src.start, src_end);
                if (cur == nil) return false;
                if (frame_idx > 0 && [cur stepInPresentationOrderByCount:frame_idx] < frame_idx) {
                    return false;
                }
                if (!sample_overlaps_edit_source(
                        cur.presentationTimeStamp, cur.currentSampleDuration, seg_src.start, src_end)) {
                    return false;
                }
                target_cursor = cur;
                has_seg_mapping = !CMTIMERANGE_IS_INVALID(seg_dst);
            }
        } else {
            int64_t rem = frame_idx;
            for (AVAssetTrackSegment* seg in segs) {
                if (seg.empty) continue;
                CMTimeRange src = seg.timeMapping.source;
                CMTimeRange dst = seg.timeMapping.target;
                if (CMTIMERANGE_IS_INVALID(src) || !CMTIME_IS_NUMERIC(src.start) ||
                    !CMTIME_IS_NUMERIC(src.duration)) {
                    continue;
                }
                const CMTime src_end = CMTimeAdd(src.start, src.duration);
                AVSampleCursor* cur = find_first_sample_in_edit_source(track, src.start, src_end);
                while (cur != nil &&
                       sample_overlaps_edit_source(
                           cur.presentationTimeStamp, cur.currentSampleDuration, src.start, src_end)) {
                    if (rem == 0) {
                        target_cursor = cur;
                        seg_src = src;
                        seg_dst = dst;
                        has_seg_mapping = !CMTIMERANGE_IS_INVALID(dst);
                        break;
                    }
                    --rem;
                    if ([cur stepInPresentationOrderByCount:1] == 0) {
                        break;
                    }
                }
                if (target_cursor != nil) {
                    break;
                }
            }
            if (target_cursor == nil) {
                return false;
            }
        }
    }

    const CMTime sample_pts = target_cursor.presentationTimeStamp;
    if (has_seg_mapping) {
        CMTime mapped = CMTimeMapTimeFromRangeToRange(sample_pts, seg_src, seg_dst);
        if (CMTIME_IS_VALID(mapped)) {
            if (CMTIME_IS_NUMERIC(seg_dst.start) && CMTimeCompare(mapped, seg_dst.start) < 0) {
                mapped = seg_dst.start;
            }
            out_target_track_time = mapped;
        } else {
            out_target_track_time = detail::map_sample_pts_to_track_time(track, sample_pts);
        }
    } else {
        out_target_track_time = detail::map_sample_pts_to_track_time(track, sample_pts);
    }

    AVSampleCursor* kf_cursor = [target_cursor copy];
    out_keyframe_track_time = kCMTimeZero;
    while (true) {
        AVSampleCursorSyncInfo si = kf_cursor.currentSampleSyncInfo;
        CMTime kf_pts = kf_cursor.presentationTimeStamp;
        if (si.sampleIsFullSync && CMTimeCompare(kf_pts, sample_pts) <= 0) {
            CMTime kf_mapped = has_seg_mapping
                                   ? CMTimeMapTimeFromRangeToRange(kf_pts, seg_src, seg_dst)
                                   : detail::map_sample_pts_to_track_time(track, kf_pts);
            if (!CMTIME_IS_VALID(kf_mapped) || CMTimeCompare(kf_mapped, kCMTimeZero) < 0) {
                kf_mapped = kCMTimeZero;
            }
            if (CMTIME_IS_VALID(out_target_track_time) &&
                CMTimeCompare(kf_mapped, out_target_track_time) > 0) {
                kf_mapped = out_target_track_time;
            }
            out_keyframe_track_time = kf_mapped;
            break;
        }
        if ([kf_cursor stepInDecodeOrderByCount:-1] == 0) {
            out_keyframe_track_time = kCMTimeZero;
            break;
        }
    }
    return true;
}

}  // namespace

struct StreamDecoder::Impl {
    // -------------------------------------------------------------------------
    // Shared Asset / Config State
    // -------------------------------------------------------------------------
    AVURLAsset* asset = nil;
    AVAssetTrack* track = nil;

    VideoInfo info{};
    PreprocessConfig cfg{};
    OSType preferred_pixel_format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    CFStringRef explicit_ycbcr_matrix = nullptr;
    CFStringRef explicit_color_primaries = nullptr;
    CFStringRef explicit_transfer_function = nullptr;
    int32_t prefetch_depth = 4;
    bool opened = false;
    bool use_direct_vt = false;
    std::string last_error;
    std::atomic<int64_t> current_frame_idx{0};

    // -------------------------------------------------------------------------
    // Fast Path: Direct Zero-Copy mmap + Parallel Open-GOP VTDecompressionSession
    // -------------------------------------------------------------------------
    detail::MappedFile mapped_file;
    std::vector<CMFormatDescriptionRef> format_descs;
    std::vector<StreamSampleMeta> samples;
    std::vector<int64_t> pts_to_decode;
    std::vector<size_t> sample_owner_gop;
    std::vector<StreamGopTask> gops;
    bool gops_partition_contiguous = false;
    size_t direct_num_workers = 1;
    int64_t direct_max_window = 24;
    int64_t direct_metal_window = 4;
    VTDecompressionSessionRef prewarmed_session_0 = nullptr;

    static constexpr int64_t kNoDirectError = std::numeric_limits<int64_t>::max();

    std::mutex state_mutex;
    std::condition_variable state_cv;
    std::vector<std::thread> direct_workers;
    std::array<StreamRingSlot, kStreamRingSize> ring{};
    std::vector<uint8_t> gop_done;
    std::vector<int64_t> gop_max_delivered_pts;
    std::vector<uint64_t> orphan_tickets;
    std::atomic<size_t> staged_pb_count{0};
    int64_t single_max_delivered_pts = -1;
    int64_t consumer_next_pts = 0;
    int64_t min_output_pts_idx = 0;
    int64_t total_frames = 0;
    int64_t direct_error_pts = kNoDirectError;
    size_t next_gop_to_claim = 0;
    size_t active_workers = 0;
    size_t throttled_workers = 0;
    bool consumer_waiting = false;
    bool direct_stop = false;
    bool direct_all_done = false;

    void record_direct_error_locked(int64_t err_pts, const std::string& msg) {
        if (err_pts < 0) err_pts = 0;
        if (err_pts < direct_error_pts) {
            direct_error_pts = err_pts;
            last_error = msg;
        } else if (last_error.empty()) {
            last_error = msg;
        }
    }

    // -------------------------------------------------------------------------
    // Fallback Path: AVAssetReader + Background Producer Thread
    // -------------------------------------------------------------------------
    AVAssetReader* reader = nil;
    AVAssetReaderTrackOutput* output = nil;
    std::thread producer_thread;
    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<PrefetchedFrame> queue;
    bool stop_requested = false;
    bool eof = false;
    std::vector<uint64_t> pending_tickets;
    CMTime min_output_pts = kCMTimeInvalid;

    ~Impl() { close(); }

    // -------------------------------------------------------------------------
    // Shared Metal Enqueue Helper for a CVPixelBuffer
    // -------------------------------------------------------------------------
    bool dispatch_pb_to_metal(CVPixelBufferRef pb,
                              std::shared_ptr<BufferSlot>& out_slot,
                              TensorDesc& out_desc,
                              uint64_t& out_ticket) {
        CGRect clean_rect = CVImageBufferGetCleanRect(pb);
        const int32_t src_w =
            (clean_rect.size.width > 0.0)
                ? static_cast<int32_t>(std::lround(clean_rect.size.width))
                : static_cast<int32_t>(CVPixelBufferGetWidth(pb));
        const int32_t src_h =
            (clean_rect.size.height > 0.0)
                ? static_cast<int32_t>(std::lround(clean_rect.size.height))
                : static_cast<int32_t>(CVPixelBufferGetHeight(pb));

        const bool swap_wh = (cfg.rotation == 90 || cfg.rotation == 270);
        const int32_t oriented_w = swap_wh ? src_h : src_w;
        const int32_t oriented_h = swap_wh ? src_w : src_h;

        int32_t out_w = 0;
        int32_t out_h = 0;
        cfg.resolve_dimensions(oriented_w, oriented_h, out_w, out_h);

        PreprocessConfig frame_cfg = cfg;
        frame_cfg.width = out_w;
        frame_cfg.height = out_h;
        const size_t frame_bytes = frame_cfg.frame_bytes(out_w, out_h);

        std::shared_ptr<BufferSlot> slot = DualGateBufferPool::shared().acquire(frame_bytes);
        if (!slot) {
            return false;
        }

        detail::patch_guessed_color_attachments(
            pb, explicit_ycbcr_matrix, explicit_color_primaries, explicit_transfer_function);

        const uint64_t ticket = MetalProcessor::shared().enqueue_frame(
            pb, frame_cfg, slot, /*dst_elem_offset=*/0, nullptr);
        if (ticket == 0) {
            return false;
        }

        out_slot = std::move(slot);
        out_desc = TensorDesc::make_frame(
            out_h, out_w, frame_cfg.format, frame_cfg.dtype, frame_cfg.layout, Device::METAL);
        out_ticket = ticket;
        return true;
    }

    // -------------------------------------------------------------------------
    // Direct VT Fast Path Implementation
    // -------------------------------------------------------------------------
    static void direct_vt_callback(void* decompressionOutputRefCon,
                                   void* sourceFrameRefCon,
                                   OSStatus status,
                                   VTDecodeInfoFlags infoFlags,
                                   CVImageBufferRef imageBuffer,
                                   CMTime /*presentationTimeStamp*/,
                                   CMTime /*presentationDuration*/) {
        if (!decompressionOutputRefCon || !sourceFrameRefCon) {
            return;
        }
        auto* self = static_cast<Impl*>(decompressionOutputRefCon);
        const int64_t pts_idx = static_cast<int64_t>(reinterpret_cast<intptr_t>(sourceFrameRefCon)) - 1;
        if (pts_idx < 0) {
            return;
        }

        if (status != noErr || imageBuffer == nullptr ||
            (infoFlags & kVTDecodeInfo_FrameDropped) != 0) {
            std::lock_guard<std::mutex> lk(self->state_mutex);
            self->record_direct_error_locked(
                pts_idx,
                "VideoToolbox stream decode error (pts_idx=" + std::to_string(pts_idx) +
                    ", OSStatus=" + std::to_string(static_cast<int>(status)) + ")");
            self->state_cv.notify_all();
            return;
        }

        bool dispatch_now = false;
        {
            std::unique_lock<std::mutex> lk(self->state_mutex);
            if (self->direct_stop || pts_idx >= self->direct_error_pts ||
                pts_idx < self->min_output_pts_idx) {
                return;
            }
            const int64_t d_delivered = self->pts_to_decode[static_cast<size_t>(pts_idx)];
            const size_t g_delivered = self->sample_owner_gop[static_cast<size_t>(d_delivered)];
            if (g_delivered < self->gop_max_delivered_pts.size() &&
                pts_idx > self->gop_max_delivered_pts[g_delivered]) {
                self->gop_max_delivered_pts[g_delivered] = pts_idx;
            }
            if (pts_idx > self->single_max_delivered_pts) {
                self->single_max_delivered_pts = pts_idx;
            }
            const size_t ridx = static_cast<size_t>(pts_idx) & kStreamRingMask;
            // Wait if ring slot from kStreamRingSize frames ago hasn't been popped yet.
            if (self->ring[ridx].state != RingSlotState::Empty) {
                self->state_cv.wait(lk, [&]() {
                    return self->direct_stop || pts_idx >= self->direct_error_pts ||
                           self->ring[ridx].state == RingSlotState::Empty;
                });
                if (self->direct_stop || pts_idx >= self->direct_error_pts) {
                    return;
                }
            }

            if (pts_idx < self->consumer_next_pts + self->direct_metal_window) {
                // Reserve slot as Dispatching so no concurrent thread can ever collide on ridx.
                self->ring[ridx].state = RingSlotState::Dispatching;
                self->ring[ridx].pts_idx = pts_idx;
                dispatch_now = true;
            } else {
                CFRetain(imageBuffer);
                self->ring[ridx].state = RingSlotState::StagedPB;
                self->ring[ridx].pts_idx = pts_idx;
                self->ring[ridx].pb = imageBuffer;
                self->staged_pb_count.fetch_add(1, std::memory_order_acq_rel);
                self->state_cv.notify_all();
                return;
            }
        }

        if (dispatch_now) {
            @autoreleasepool {
                std::shared_ptr<BufferSlot> slot;
                TensorDesc desc;
                uint64_t ticket = 0;
                const bool ok = self->dispatch_pb_to_metal(imageBuffer, slot, desc, ticket);

                std::lock_guard<std::mutex> lk(self->state_mutex);
                const size_t ridx = static_cast<size_t>(pts_idx) & kStreamRingMask;
                if (!ok) {
                    if (self->ring[ridx].state == RingSlotState::Dispatching &&
                        self->ring[ridx].pts_idx == pts_idx) {
                        self->ring[ridx].state = RingSlotState::Empty;
                        self->ring[ridx].pts_idx = -1;
                    }
                    self->record_direct_error_locked(
                        pts_idx, "MetalProcessor::enqueue_frame failed during streaming");
                    self->state_cv.notify_all();
                    return;
                }
                if (self->direct_stop || pts_idx >= self->direct_error_pts) {
                    if (self->ring[ridx].state == RingSlotState::Dispatching &&
                        self->ring[ridx].pts_idx == pts_idx) {
                        self->ring[ridx].state = RingSlotState::Empty;
                        self->ring[ridx].pts_idx = -1;
                    }
                    self->orphan_tickets.push_back(ticket);
                    self->state_cv.notify_all();
                    return;
                }
                if (self->ring[ridx].state == RingSlotState::Dispatching &&
                    self->ring[ridx].pts_idx == pts_idx) {
                    self->ring[ridx].state = RingSlotState::InMetal;
                    self->ring[ridx].buffer = std::move(slot);
                    self->ring[ridx].desc = std::move(desc);
                    self->ring[ridx].ticket = ticket;
                } else {
                    self->orphan_tickets.push_back(ticket);
                }
                self->state_cv.notify_all();
            }
        }
    }

    VTDecompressionSessionRef create_direct_vt_session(CMFormatDescriptionRef fmt_desc) {
        if (!fmt_desc) return nullptr;
        @autoreleasepool {
            NSDictionary* decoder_spec = @{
                (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder : @YES,
            };
            NSDictionary* dst_attrs = detail::make_pixel_buffer_attributes(preferred_pixel_format);

            VTDecompressionOutputCallbackRecord cb_rec{};
            cb_rec.decompressionOutputCallback = direct_vt_callback;
            cb_rec.decompressionOutputRefCon = this;

            VTDecompressionSessionRef sess = nullptr;
            OSStatus st = VTDecompressionSessionCreate(
                kCFAllocatorDefault,
                fmt_desc,
                (__bridge CFDictionaryRef)decoder_spec,
                (__bridge CFDictionaryRef)dst_attrs,
                &cb_rec,
                &sess);
            if (st != noErr || sess == nullptr) {
                sess = nullptr;
                st = VTDecompressionSessionCreate(
                    kCFAllocatorDefault,
                    fmt_desc,
                    nullptr,
                    (__bridge CFDictionaryRef)dst_attrs,
                    &cb_rec,
                    &sess);
            }
            if (st != noErr || sess == nullptr) {
                return nullptr;
            }
            return sess;
        }
    }

    void direct_worker_loop(size_t worker_id) {
        VTDecompressionSessionRef session = nullptr;
        uint16_t session_fmt_idx = UINT16_MAX;
        if (worker_id == 0u && prewarmed_session_0 != nullptr) {
            session = prewarmed_session_0;
            prewarmed_session_0 = nullptr;
            session_fmt_idx = 0u;
        }

        auto ensure_session = [&](CMFormatDescriptionRef fmt_desc, uint16_t fmt_idx) -> bool {
            if (!fmt_desc) return false;
            if (session != nullptr &&
                (session_fmt_idx == fmt_idx ||
                 VTDecompressionSessionCanAcceptFormatDescription(session, fmt_desc))) {
                session_fmt_idx = fmt_idx;
                return true;
            }
            if (session != nullptr) {
                VTDecompressionSessionWaitForAsynchronousFrames(session);
                VTDecompressionSessionInvalidate(session);
                CFRelease(session);
                session = nullptr;
                session_fmt_idx = UINT16_MAX;
            }
            session = create_direct_vt_session(fmt_desc);
            if (session != nullptr) {
                session_fmt_idx = fmt_idx;
            }
            return session != nullptr;
        };

        auto feed_sample = [&](int64_t decode_idx,
                               int64_t output_pts_idx,
                               int64_t fallback_err_pts) -> bool {
            const StreamSampleMeta& m = samples[static_cast<size_t>(decode_idx)];
            const int64_t err_pts = (output_pts_idx >= 0) ? output_pts_idx : fallback_err_pts;
            CMFormatDescriptionRef fd = format_descs[m.fmt_idx];
            if (!ensure_session(fd, m.fmt_idx)) {
                std::lock_guard<std::mutex> lk(state_mutex);
                record_direct_error_locked(
                    err_pts, "Failed to create VTDecompressionSession for stream worker");
                state_cv.notify_all();
                return false;
            }

            CMSampleBufferRef sbuf = detail::create_mmap_sample_buffer(
                mapped_file.data + static_cast<size_t>(m.storage_offset),
                static_cast<size_t>(m.storage_length),
                fd,
                m.pts,
                m.dts,
                m.duration);
            if (!sbuf) {
                std::lock_guard<std::mutex> lk(state_mutex);
                record_direct_error_locked(
                    err_pts, "Failed to build zero-copy CMSampleBuffer from mmap");
                state_cv.notify_all();
                return false;
            }

            VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
            void* refcon = nullptr;
            if (output_pts_idx >= min_output_pts_idx) {
                refcon = reinterpret_cast<void*>(static_cast<intptr_t>(output_pts_idx + 1));
            } else {
                flags |= kVTDecodeFrame_DoNotOutputFrame;
            }

            VTDecodeInfoFlags info_flags = 0;
            OSStatus st = VTDecompressionSessionDecodeFrame(
                session, sbuf, flags, refcon, &info_flags);
            CFRelease(sbuf);
            if (st != noErr) {
                std::lock_guard<std::mutex> lk(state_mutex);
                record_direct_error_locked(
                    err_pts,
                    "VTDecompressionSessionDecodeFrame failed (decode_idx=" +
                        std::to_string(decode_idx) + ", OSStatus=" +
                        std::to_string(static_cast<int>(st)) + ")");
                state_cv.notify_all();
                return false;
            }
            if (refcon != nullptr && (info_flags & kVTDecodeInfo_FrameDropped) != 0) {
                std::lock_guard<std::mutex> lk(state_mutex);
                record_direct_error_locked(
                    output_pts_idx,
                    "VideoToolbox dropped frame synchronously (pts_idx=" +
                        std::to_string(output_pts_idx) + ")");
                state_cv.notify_all();
                return false;
            }
            return true;
        };

        // Sliding-window throttle + deterministic fail-fast check for silently dropped frames.
        // Normal streaming hits ZERO VT flushes; if VT silently drops a corrupted frame, either:
        //   (a) this session has already delivered a frame >= target_p + 4 in presentation order
        //       while target_p is still Empty (immune to arbitrary B-pyramid reorder depth), or
        //   (b) the sliding window fills while consumer is waiting on target_p for 100 ms.
        // In both cases we drain `session` with VTDecompressionSessionWaitForAsynchronousFrames
        // and re-check ring[target_p] before declaring an error (zero false positives).
        auto wait_for_window_and_check_drops = [&](int64_t throttle_pts,
                                                   size_t owned_g_start,
                                                   size_t owned_g_end,
                                                   int64_t last_fed_d,
                                                   bool allow_le_consumer) -> bool {
            constexpr int64_t kDropCheckLeadPts = 4;
            constexpr auto kDropCheckTimeout = std::chrono::milliseconds(100);
            const int64_t owned_max_pts =
                (owned_g_end < gops.size()) ? gops[owned_g_end].max_pts : (total_frames - 1);

            std::unique_lock<std::mutex> lk(state_mutex);

            auto should_abort = [&]() -> bool {
                return direct_stop || direct_error_pts <= owned_max_pts;
            };

            auto target_missing_and_fed = [&](int64_t& out_tp, size_t& out_tg) -> bool {
                const int64_t tp = consumer_next_pts;
                if (tp < 0 || tp >= total_frames || tp >= direct_error_pts) return false;
                const size_t tridx = static_cast<size_t>(tp) & kStreamRingMask;
                if (ring[tridx].state != RingSlotState::Empty) return false;
                const int64_t td = pts_to_decode[static_cast<size_t>(tp)];
                if (last_fed_d < td) return false;
                const size_t tg = sample_owner_gop[static_cast<size_t>(td)];
                if (tg < owned_g_start || tg > owned_g_end) return false;
                out_tp = tp;
                out_tg = tg;
                return true;
            };

            auto session_max_delivered_pts = [&](size_t tg) -> int64_t {
                if (direct_num_workers == 1u) {
                    return single_max_delivered_pts;
                }
                int64_t best = -1;
                for (size_t g = tg; g <= owned_g_end && g < gop_max_delivered_pts.size(); ++g) {
                    best = std::max(best, gop_max_delivered_pts[g]);
                }
                return best;
            };

            auto delivered_past_target = [&](int64_t tp, size_t tg) -> bool {
                return session_max_delivered_pts(tg) >= tp + kDropCheckLeadPts;
            };

            auto flush_and_verify_target = [&](int64_t checked_p) -> bool {
                if (session == nullptr) return true;
                lk.unlock();
                VTDecompressionSessionWaitForAsynchronousFrames(session);
                lk.lock();
                if (should_abort()) {
                    return false;
                }
                const size_t tridx = static_cast<size_t>(checked_p) & kStreamRingMask;
                if (consumer_next_pts == checked_p && ring[tridx].state == RingSlotState::Empty) {
                    record_direct_error_locked(
                        checked_p,
                        "VideoToolbox silently dropped frame (pts_idx=" +
                            std::to_string(checked_p) + ")");
                    state_cv.notify_all();
                    return false;
                }
                return true;
            };

            auto window_open = [&]() -> bool {
                if (allow_le_consumer && throttle_pts <= consumer_next_pts) {
                    return true;
                }
                return throttle_pts < consumer_next_pts + direct_max_window;
            };

            // Trigger A: fail fast even before hitting window limit if VT has already delivered
            // presentation-order frames past a missing consumer_next_pts that we already fed.
            if (!should_abort()) {
                int64_t tp = -1;
                size_t tg = 0;
                if (target_missing_and_fed(tp, tg) && delivered_past_target(tp, tg)) {
                    if (!flush_and_verify_target(tp)) {
                        return false;
                    }
                }
            }

            // Sliding-window throttle loop with Trigger B deadlock-breaker.
            while (!should_abort() && !window_open()) {
                int64_t tp = -1;
                size_t tg = 0;
                const bool missing = target_missing_and_fed(tp, tg);
                if (missing && delivered_past_target(tp, tg)) {
                    if (!flush_and_verify_target(tp)) {
                        return false;
                    }
                    continue;
                }

                if (missing && consumer_waiting) {
                    ++throttled_workers;
                    state_cv.wait_for(lk, kDropCheckTimeout, [&]() {
                        if (should_abort() || window_open()) return true;
                        const size_t tridx = static_cast<size_t>(tp) & kStreamRingMask;
                        if (consumer_next_pts != tp || ring[tridx].state != RingSlotState::Empty) {
                            return true;
                        }
                        return delivered_past_target(tp, tg);
                    });
                    --throttled_workers;

                    if (should_abort()) {
                        return false;
                    }
                    const size_t tridx = static_cast<size_t>(tp) & kStreamRingMask;
                    if (consumer_next_pts == tp && ring[tridx].state == RingSlotState::Empty &&
                        (consumer_waiting || delivered_past_target(tp, tg))) {
                        if (!flush_and_verify_target(tp)) {
                            return false;
                        }
                    }
                    continue;
                }

                ++throttled_workers;
                state_cv.wait(lk, [&]() {
                    if (should_abort() || window_open()) return true;
                    int64_t cur_tp = -1;
                    size_t cur_tg = 0;
                    if (target_missing_and_fed(cur_tp, cur_tg)) {
                        if (consumer_waiting || delivered_past_target(cur_tp, cur_tg)) {
                            return true;
                        }
                    }
                    return false;
                });
                --throttled_workers;
            }

            return !should_abort();
        };

        if (direct_num_workers == 1u) {
            // Single-worker continuous fast path: decode sequentially with ZERO inter-GOP flushes
            // and ZERO duplicate CRA decodes!
            size_t start_gop = 0;
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                start_gop = next_gop_to_claim;
                next_gop_to_claim = gops.size();
            }
            const size_t last_gop = gops.empty() ? 0u : (gops.size() - 1u);
            const int64_t start_d =
                (start_gop < gops.size()) ? gops[start_gop].start_decode_idx : 0;
            const int64_t start_d_pts =
                (start_d < static_cast<int64_t>(samples.size()))
                    ? samples[static_cast<size_t>(start_d)].pts_idx
                    : 0;
            const int64_t n = static_cast<int64_t>(samples.size());
            int64_t last_fed_d = -1;

            @autoreleasepool {
                for (int64_t d = start_d; d < n; ++d) {
                    const int64_t p = samples[static_cast<size_t>(d)].pts_idx;
                    // After a mid-stream seek onto an Open-GOP CRA, skip leading RASLs
                    // whose prior GOP was not decoded.
                    if (start_gop > 0 && d > start_d && p < start_d_pts) {
                        continue;
                    }
                    if (!wait_for_window_and_check_drops(
                            p, start_gop, last_gop, last_fed_d, /*allow_le_consumer=*/false)) {
                        break;
                    }
                    if (!feed_sample(d, p, p)) {
                        break;
                    }
                    last_fed_d = d;
                }
            }
            if (session != nullptr) {
                VTDecompressionSessionWaitForAsynchronousFrames(session);
            }
            {
                std::lock_guard<std::mutex> lk(state_mutex);
                for (size_t g = start_gop; g < gop_done.size(); ++g) {
                    gop_done[g] = 1u;
                }
            }
            state_cv.notify_all();
        } else {
            // Multi-worker parallel Open-GOP streaming: each worker claims 1 or 2 contiguous GOPs
            // (merging consecutive GOPs up to direct_max_window frames eliminates half of all
            // Open-GOP CRA re-decodes and inter-GOP VT flushes while preserving O(1) seek!).
            const bool allow_pair_merge = (direct_max_window >= 128);
            const int64_t max_pair_frames = std::min<int64_t>(132, direct_max_window);
            while (true) {
                size_t g_start = 0;
                size_t g_end = 0;
                {
                    std::unique_lock<std::mutex> lk(state_mutex);
                    state_cv.wait(lk, [&]() {
                        if (direct_stop || next_gop_to_claim >= gops.size()) {
                            return true;
                        }
                        const size_t cand = next_gop_to_claim;
                        if (gops[cand].min_pts >= direct_error_pts) {
                            return true;
                        }
                        if (gops[cand].min_pts <= consumer_next_pts) {
                            return true;
                        }
                        return gops[cand].min_pts < consumer_next_pts + direct_max_window;
                    });
                    if (direct_stop || next_gop_to_claim >= gops.size() ||
                        gops[next_gop_to_claim].min_pts >= direct_error_pts) {
                        break;
                    }
                    g_start = next_gop_to_claim;
                    g_end = g_start;
                    // Pair with the immediately following GOP if total frames fit comfortably in window
                    // and enough remaining GOPs exist so all workers stay saturated.
                    if (allow_pair_merge && g_start + 1 < gops.size() &&
                        gops[g_start + 1].min_pts < direct_error_pts) {
                        const int64_t combined_frames =
                            gops[g_start + 1].max_pts - gops[g_start].min_pts + 1;
                        const size_t min_rem_for_pair =
                            (direct_num_workers <= 2u) ? 3u : (direct_num_workers * 2u);
                        if (combined_frames <= max_pair_frames &&
                            (gops.size() - g_start >= min_rem_for_pair ||
                             (direct_num_workers <= 2u && g_start > 0))) {
                            g_end = g_start + 1;
                        }
                    }
                    next_gop_to_claim = g_end + 1;
                }

                // Feed contiguous range [g_start .. g_end] continuously with ZERO duplicate CRA
                // and ZERO inter-GOP flush inside the pair!
                bool ok = true;
                int64_t last_fed_d = -1;
                @autoreleasepool {
                    if (g_start == g_end) {
                        const StreamGopTask& task = gops[g_start];
                        for (const auto& step : task.steps) {
                            const int64_t throttle_pts =
                                (step.output_pts_idx >= 0)
                                    ? step.output_pts_idx
                                    : samples[static_cast<size_t>(step.decode_idx)].pts_idx;
                            if (!wait_for_window_and_check_drops(
                                    throttle_pts, g_start, g_end, last_fed_d,
                                    /*allow_le_consumer=*/true)) {
                                ok = false;
                                break;
                            }
                            if (!feed_sample(step.decode_idx, step.output_pts_idx, task.min_pts)) {
                                ok = false;
                                break;
                            }
                            last_fed_d = step.decode_idx;
                        }
                    } else {
                        // Continuous feed across [g_start .. g_end]:
                        // Start at gops[g_start].start_decode_idx, skip leading RASLs of g_start (if g_start > 0),
                        // feed every sample through end of g_end continuously (including g_start+1's CRA & RASLs
                        // once each with output!), plus any tail Open-GOP RASLs from gops[g_end]'s tail steps!
                        const int64_t chunk_start_d = gops[g_start].start_decode_idx;
                        const int64_t chunk_start_pts =
                            samples[static_cast<size_t>(chunk_start_d)].pts_idx;
                        const int64_t chunk_own_end_d =
                            (g_end + 1 < gops.size())
                                ? (gops[g_end + 1].start_decode_idx - 1)
                                : (static_cast<int64_t>(samples.size()) - 1);

                        for (int64_t d = chunk_start_d; d <= chunk_own_end_d; ++d) {
                            const int64_t p = samples[static_cast<size_t>(d)].pts_idx;
                            if (g_start > 0 && d > chunk_start_d && p < chunk_start_pts) {
                                continue;
                            }
                            if (!wait_for_window_and_check_drops(
                                    p, g_start, g_end, last_fed_d, /*allow_le_consumer=*/true)) {
                                ok = false;
                                break;
                            }
                            if (!feed_sample(d, p, p)) {
                                ok = false;
                                break;
                            }
                            last_fed_d = d;
                        }

                        // Append any Open-GOP tail steps owned by gops[g_end] (beyond chunk_own_end_d).
                        if (ok) {
                            for (const auto& step : gops[g_end].steps) {
                                if (step.decode_idx <= chunk_own_end_d) {
                                    continue;
                                }
                                const int64_t throttle_pts =
                                    (step.output_pts_idx >= 0)
                                        ? step.output_pts_idx
                                        : samples[static_cast<size_t>(step.decode_idx)].pts_idx;
                                if (!wait_for_window_and_check_drops(
                                        throttle_pts, g_start, g_end, last_fed_d,
                                        /*allow_le_consumer=*/true)) {
                                    ok = false;
                                    break;
                                }
                                if (!feed_sample(
                                        step.decode_idx, step.output_pts_idx, gops[g_end].min_pts)) {
                                    ok = false;
                                    break;
                                }
                                last_fed_d = step.decode_idx;
                            }
                        }
                    }
                }
                if (session != nullptr) {
                    VTDecompressionSessionWaitForAsynchronousFrames(session);
                }
                {
                    std::lock_guard<std::mutex> lk(state_mutex);
                    for (size_t g = g_start; g <= g_end && g < gop_done.size(); ++g) {
                        gop_done[g] = 1u;
                    }
                }
                state_cv.notify_all();
                if (!ok) {
                    break;
                }
            }
        }

        if (session != nullptr) {
            VTDecompressionSessionWaitForAsynchronousFrames(session);
            VTDecompressionSessionInvalidate(session);
            CFRelease(session);
            session = nullptr;
        }

        {
            std::lock_guard<std::mutex> lk(state_mutex);
            if (active_workers > 0) {
                --active_workers;
            }
            if (active_workers == 0) {
                direct_all_done = true;
            }
        }
        state_cv.notify_all();
    }

    void stop_direct_workers() {
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            direct_stop = true;
        }
        state_cv.notify_all();

        for (auto& th : direct_workers) {
            if (th.joinable()) {
                th.join();
            }
        }
        direct_workers.clear();

        // Collect all remaining tickets and release any unconsumed staged CVPixelBuffers.
        std::vector<uint64_t> tickets_to_wait;
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            tickets_to_wait.swap(orphan_tickets);
            for (auto& slot : ring) {
                if (slot.state == RingSlotState::StagedPB && slot.pb != nullptr) {
                    CFRelease(slot.pb);
                    slot.pb = nullptr;
                } else if (slot.state == RingSlotState::InMetal && slot.ticket != 0) {
                    tickets_to_wait.push_back(slot.ticket);
                }
                slot.buffer.reset();
                slot.desc = TensorDesc{};
                slot.ticket = 0;
                slot.pts_idx = -1;
                slot.state = RingSlotState::Empty;
            }
            direct_stop = false;
            direct_all_done = false;
            direct_error_pts = kNoDirectError;
            active_workers = 0;
            throttled_workers = 0;
            consumer_waiting = false;
            single_max_delivered_pts = -1;
            staged_pb_count.store(0, std::memory_order_release);
            std::fill(gop_done.begin(), gop_done.end(), uint8_t{0});
            std::fill(gop_max_delivered_pts.begin(), gop_max_delivered_pts.end(), int64_t{-1});
        }

        auto& processor = MetalProcessor::shared();
        for (uint64_t t : tickets_to_wait) {
            if (t != 0) {
                processor.wait_ticket(t);
            }
        }
    }

    void start_direct_workers(int64_t start_pts_idx) {
        size_t start_gop = 0;
        if (start_pts_idx > 0 && start_pts_idx < total_frames) {
            const int64_t d = pts_to_decode[static_cast<size_t>(start_pts_idx)];
            start_gop = sample_owner_gop[static_cast<size_t>(d)];
        }
        const size_t remaining_gops =
            (start_gop < gops.size()) ? (gops.size() - start_gop) : 0u;
        const size_t workers_to_launch =
            std::max<size_t>(1u, std::min<size_t>(direct_num_workers, remaining_gops));

        {
            std::lock_guard<std::mutex> lk(state_mutex);
            consumer_next_pts = start_pts_idx;
            min_output_pts_idx = start_pts_idx;
            next_gop_to_claim = start_gop;
            direct_stop = false;
            direct_all_done = false;
            direct_error_pts = kNoDirectError;
            active_workers = workers_to_launch;
            throttled_workers = 0;
            consumer_waiting = false;
            single_max_delivered_pts = -1;
            staged_pb_count.store(0, std::memory_order_release);
            gop_done.assign(gops.size(), uint8_t{0});
            gop_max_delivered_pts.assign(gops.size(), int64_t{-1});
        }

        direct_workers.reserve(workers_to_launch);
        for (size_t wi = 0; wi < workers_to_launch; ++wi) {
            direct_workers.emplace_back([this, wi]() { direct_worker_loop(wi); });
        }
    }

    // Pump any StagedPB frames inside [from_pts .. to_pts) onto the Metal GPU so GPU work
    // overlaps with decoding and Python consumption. Lock-free fast-exit when nothing is staged.
    void pump_staged_to_metal(int64_t from_pts, int64_t to_pts) {
        if (from_pts >= to_pts || staged_pb_count.load(std::memory_order_acquire) == 0u) {
            return;
        }
        std::vector<std::pair<int64_t, CVPixelBufferRef>> ready_pbs;
        {
            std::lock_guard<std::mutex> lk(state_mutex);
            const int64_t limit = std::min(to_pts, total_frames);
            for (int64_t p = from_pts; p < limit; ++p) {
                const size_t ridx = static_cast<size_t>(p) & kStreamRingMask;
                if (ring[ridx].state == RingSlotState::StagedPB && ring[ridx].pts_idx == p &&
                    ring[ridx].pb != nullptr) {
                    ready_pbs.emplace_back(p, ring[ridx].pb);
                    ring[ridx].pb = nullptr;
                    ring[ridx].state = RingSlotState::Dispatching;
                    staged_pb_count.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
        }
        if (ready_pbs.empty()) return;

        @autoreleasepool {
            for (auto& [p, pb] : ready_pbs) {
                std::shared_ptr<BufferSlot> slot;
                TensorDesc desc;
                uint64_t ticket = 0;
                const bool ok = dispatch_pb_to_metal(pb, slot, desc, ticket);
                CFRelease(pb);

                std::lock_guard<std::mutex> lk(state_mutex);
                const size_t ridx = static_cast<size_t>(p) & kStreamRingMask;
                if (!ok) {
                    if (ring[ridx].state == RingSlotState::Dispatching && ring[ridx].pts_idx == p) {
                        ring[ridx].state = RingSlotState::Empty;
                        ring[ridx].pts_idx = -1;
                    }
                    record_direct_error_locked(
                        p, "MetalProcessor::enqueue_frame failed pumping staged frame");
                    state_cv.notify_all();
                    continue;
                }
                if (!direct_stop && p < direct_error_pts &&
                    ring[ridx].state == RingSlotState::Dispatching &&
                    ring[ridx].pts_idx == p) {
                    ring[ridx].state = RingSlotState::InMetal;
                    ring[ridx].buffer = std::move(slot);
                    ring[ridx].desc = std::move(desc);
                    ring[ridx].ticket = ticket;
                } else {
                    if (ring[ridx].state == RingSlotState::Dispatching && ring[ridx].pts_idx == p) {
                        ring[ridx].state = RingSlotState::Empty;
                        ring[ridx].pts_idx = -1;
                    }
                    orphan_tickets.push_back(ticket);
                }
            }
        }
        state_cv.notify_all();
    }

    bool read_next_direct(std::shared_ptr<BufferSlot>& out_slot, TensorDesc& out_desc) {
        if (consumer_next_pts >= total_frames) {
            return false;
        }

        const int64_t target_p = consumer_next_pts;
        const size_t ridx = static_cast<size_t>(target_p) & kStreamRingMask;
        const size_t owner_gop =
            sample_owner_gop[static_cast<size_t>(pts_to_decode[static_cast<size_t>(target_p)])];

        // First pump any staged CVPixelBuffers in the Metal prefetch window onto Metal.
        pump_staged_to_metal(target_p, target_p + direct_metal_window);

        CVPixelBufferRef staged_pb = nullptr;
        std::shared_ptr<BufferSlot> slot;
        TensorDesc desc;
        uint64_t ticket = 0;

        {
            std::unique_lock<std::mutex> lk(state_mutex);
            auto is_ready_or_done = [&]() -> bool {
                if (direct_stop || target_p >= direct_error_pts) return true;
                if ((ring[ridx].state == RingSlotState::InMetal ||
                     ring[ridx].state == RingSlotState::StagedPB) &&
                    ring[ridx].pts_idx == target_p) {
                    return true;
                }
                if (ring[ridx].state == RingSlotState::Dispatching &&
                    ring[ridx].pts_idx == target_p) {
                    return false;
                }
                if (direct_all_done) return true;
                // If the owning GOP has completely flushed VT callbacks and slot is still Empty,
                // VideoToolbox silently dropped this corrupted frame; fail fast instead of stalling.
                if (owner_gop < gop_done.size() && gop_done[owner_gop] != 0u &&
                    ring[ridx].state == RingSlotState::Empty) {
                    return true;
                }
                return false;
            };
            if (!is_ready_or_done()) {
                consumer_waiting = true;
                if (ring[ridx].state == RingSlotState::Empty && throttled_workers > 0u) {
                    state_cv.notify_all();
                }
                state_cv.wait(lk, is_ready_or_done);
                consumer_waiting = false;
            }

            if (!direct_stop && target_p < direct_error_pts &&
                ring[ridx].state == RingSlotState::InMetal && ring[ridx].pts_idx == target_p) {
                slot = std::move(ring[ridx].buffer);
                desc = std::move(ring[ridx].desc);
                ticket = ring[ridx].ticket;
                ring[ridx].ticket = 0;
                ring[ridx].pts_idx = -1;
                ring[ridx].state = RingSlotState::Empty;
            } else if (!direct_stop && target_p < direct_error_pts &&
                       ring[ridx].state == RingSlotState::StagedPB &&
                       ring[ridx].pts_idx == target_p && ring[ridx].pb != nullptr) {
                staged_pb = ring[ridx].pb;
                ring[ridx].pb = nullptr;
                ring[ridx].pts_idx = -1;
                ring[ridx].state = RingSlotState::Empty;
                staged_pb_count.fetch_sub(1, std::memory_order_acq_rel);
            } else {
                bool need_notify = false;
                if (!direct_stop && target_p < total_frames && target_p < direct_error_pts) {
                    if (direct_error_pts == kNoDirectError) {
                        record_direct_error_locked(
                            target_p,
                            "VideoToolbox silently dropped frame (pts_idx=" +
                                std::to_string(target_p) + ")");
                    } else {
                        // A decode-order error (e.g. reference P-frame at direct_error_pts) aborted
                        // this GOP before target_p could be decoded; preserve root-cause last_error
                        // while tightening direct_error_pts so remaining workers stop immediately.
                        direct_error_pts = target_p;
                    }
                    need_notify = true;
                }
                if (need_notify) {
                    lk.unlock();
                    state_cv.notify_all();
                }
                return false;
            }

            consumer_next_pts = target_p + 1;
        }

        // Wake workers immediately so sliding window advances while we finish GPU wait.
        state_cv.notify_all();

        if (staged_pb != nullptr) {
            @autoreleasepool {
                const bool ok = dispatch_pb_to_metal(staged_pb, slot, desc, ticket);
                CFRelease(staged_pb);
                if (!ok) {
                    return false;
                }
            }
        }

        // Overlap: kick off Metal for the next frame entering the prefetch window BEFORE waiting!
        pump_staged_to_metal(target_p + 1, target_p + 1 + direct_metal_window);

        MetalProcessor::shared().wait_ticket(ticket);

        out_slot = std::move(slot);
        out_desc = std::move(desc);
        current_frame_idx.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }

    bool try_init_direct_vt(const std::string& path,
                            NSURL* url,
                            AVAssetTrack* new_track,
                            const detail::TrackFormatAnalysis& analysis) {
        // Keep AVAssetReader for Dolby Vision Profile 5 proprietary reshaping.
        if (analysis.is_dolby_vision_profile5) {
            return false;
        }
        if (!mapped_file.open(path)) {
            return false;
        }

        AVSampleCursor* first_cursor = [new_track makeSampleCursorAtFirstSampleInDecodeOrder];
        if (!first_cursor) {
            mapped_file.close();
            return false;
        }

        NSArray* track_fds = new_track.formatDescriptions;
        const bool single_fmt_track = (track_fds != nil && track_fds.count == 1);
        std::vector<CMFormatDescriptionRef> new_fmts;
        if (single_fmt_track) {
            CMFormatDescriptionRef fd0 = (__bridge CMFormatDescriptionRef)track_fds[0];
            if (fd0 != nullptr) {
                new_fmts.push_back(static_cast<CMFormatDescriptionRef>(CFRetain(fd0)));
            }
        }

        auto release_fmts = [&]() {
            for (auto fd : new_fmts) {
                if (fd) CFRelease(fd);
            }
            new_fmts.clear();
        };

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

        std::vector<StreamSampleMeta> table;
        table.reserve(256);

        AVSampleCursor* scan = [first_cursor copy];
        int64_t d_idx = 0;
        bool all_mappable = true;
        NSURL* last_chunk_url = nil;
        bool last_chunk_uses_asset = true;

        while (true) {
            @autoreleasepool {
                for (int chunk = 0; chunk < 1024; ++chunk) {
                    StreamSampleMeta m{};
                    m.decode_idx = d_idx;
                    m.pts = scan.presentationTimeStamp;
                    m.dts = scan.decodeTimeStamp;
                    m.duration = scan.currentSampleDuration;

                    AVSampleCursorSyncInfo si = scan.currentSampleSyncInfo;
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
                        } else {
                            all_mappable = false;
                            goto direct_scan_done;
                        }
                    }

                    uint8_t f = 0;
                    if (si.sampleIsFullSync) f |= kStreamFlagFullSync;
                    if (si.sampleIsPartialSync && scan.samplesRequiredForDecoderRefresh == 0) {
                        f |= kStreamFlagPartialSync;
                    }
                    if (chunk_url == nil) {
                        f |= kStreamFlagUsesAssetUrl;
                    } else if (chunk_url == last_chunk_url) {
                        if (last_chunk_uses_asset) {
                            f |= kStreamFlagUsesAssetUrl;
                        }
                    } else {
                        last_chunk_url = chunk_url;
                        last_chunk_uses_asset = ([chunk_url isEqual:url] ||
                                                 [chunk_url.path isEqualToString:url.path]);
                        if (last_chunk_uses_asset) {
                            f |= kStreamFlagUsesAssetUrl;
                        }
                    }
                    m.flags = f;

                    if ((f & kStreamFlagUsesAssetUrl) == 0 ||
                        m.storage_offset < 0 ||
                        m.storage_length <= 0 ||
                        static_cast<uint64_t>(m.storage_offset) +
                                static_cast<uint64_t>(m.storage_length) >
                            mapped_file.size) {
                        all_mappable = false;
                        goto direct_scan_done;
                    }

                    table.push_back(m);
                    if ([scan stepInDecodeOrderByCount:1] == 0) {
                        goto direct_scan_done;
                    }
                    ++d_idx;
                }
            }
        }
    direct_scan_done:

        if (!all_mappable || table.empty() || new_fmts.empty()) {
            release_fmts();
            mapped_file.close();
            return false;
        }

        const size_t n = table.size();
        std::vector<int64_t> pts_map(n);
        std::iota(pts_map.begin(), pts_map.end(), int64_t{0});
        std::stable_sort(pts_map.begin(), pts_map.end(), [&](int64_t a, int64_t b) {
            return CMTimeCompare(table[static_cast<size_t>(a)].pts,
                                 table[static_cast<size_t>(b)].pts) < 0;
        });
        for (size_t p = 0; p < n; ++p) {
            table[static_cast<size_t>(pts_map[p])].pts_idx = static_cast<int64_t>(p);
        }

        // Check edit lists against actual first/last sample PTS + duration.
        const StreamSampleMeta& first_s = table[static_cast<size_t>(pts_map.front())];
        const StreamSampleMeta& last_s = table[static_cast<size_t>(pts_map.back())];
        if (!track_has_simple_untrimmed_edits(
                new_track, first_s.pts, first_s.duration, last_s.pts, last_s.duration)) {
            release_fmts();
            mapped_file.close();
            return false;
        }

        // Validate VideoToolbox session upfront and hand it directly to Worker 0 (zero wasted init!).
        VTDecompressionSessionRef probe_sess = create_direct_vt_session(new_fmts[0]);
        if (probe_sess == nullptr) {
            release_fmts();
            mapped_file.close();
            return false;
        }
        prewarmed_session_0 = probe_sess;

        // Identify clean RAP / GOP boundaries.
        // Drop tiny trailing RAPs (<= 12 frames at EOF, e.g. 1-frame final CRA) so they stay
        // merged into the preceding GOP instead of causing a duplicate CRA decode + extra flush!
        std::vector<int64_t> kfs;
        kfs.reserve(16);
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            if (i == 0 || (table[static_cast<size_t>(i)].flags &
                           (kStreamFlagFullSync | kStreamFlagPartialSync)) != 0) {
                kfs.push_back(i);
            }
        }
        while (kfs.size() >= 2u && (static_cast<int64_t>(n) - kfs.back()) <= 12) {
            kfs.pop_back();
        }

        // Build exact Open-GOP tasks & owner mapping.
        std::vector<StreamGopTask> new_gops(kfs.size());
        std::vector<size_t> new_owner(n, 0);
        std::vector<uint8_t> pts_covered(n, 0);
        bool partition_ok = true;

        for (size_t g = 0; g < kfs.size(); ++g) {
            StreamGopTask& task = new_gops[g];
            task.start_decode_idx = kfs[g];
            const int64_t own_end =
                (g + 1 < kfs.size()) ? (kfs[g + 1] - 1) : (static_cast<int64_t>(n) - 1);
            const int64_t start_pts_idx = table[static_cast<size_t>(kfs[g])].pts_idx;

            task.min_pts = static_cast<int64_t>(n);
            task.max_pts = -1;
            task.steps.reserve(static_cast<size_t>(own_end - kfs[g] + 1) + 8u);

            // 1. Feed own frames in [kfs[g] .. own_end], skipping leading RASLs owned by GOP g-1.
            for (int64_t i = kfs[g]; i <= own_end; ++i) {
                const int64_t p = table[static_cast<size_t>(i)].pts_idx;
                if (g > 0 && i > kfs[g] && p < start_pts_idx) {
                    continue;
                }
                task.steps.push_back(GopFeedStep{i, p});
                new_owner[static_cast<size_t>(i)] = g;
                task.min_pts = std::min(task.min_pts, p);
                task.max_pts = std::max(task.max_pts, p);
                if (pts_covered[static_cast<size_t>(p)] != 0) {
                    partition_ok = false;
                }
                pts_covered[static_cast<size_t>(p)] = 1;
            }

            // 2. If next GOP starts with Open-GOP CRA leading pictures (pts_idx < next_kf.pts_idx),
            //    feed next_kf (DoNotOutputFrame) + leading pictures from this GOP's intact DPB!
            if (g + 1 < kfs.size()) {
                const int64_t next_kf = kfs[g + 1];
                const int64_t next_end =
                    (g + 2 < kfs.size()) ? (kfs[g + 2] - 1) : (static_cast<int64_t>(n) - 1);
                const int64_t next_kf_pts = table[static_cast<size_t>(next_kf)].pts_idx;

                int64_t last_lead = -1;
                for (int64_t j = next_kf + 1; j <= next_end; ++j) {
                    if (table[static_cast<size_t>(j)].pts_idx < next_kf_pts) {
                        last_lead = j;
                    }
                }
                if (last_lead > next_kf) {
                    // Feed next CRA without output so leading RASLs have both backward & forward refs.
                    task.steps.push_back(GopFeedStep{next_kf, -1});
                    for (int64_t j = next_kf + 1; j <= last_lead; ++j) {
                        const int64_t jp = table[static_cast<size_t>(j)].pts_idx;
                        if (jp < next_kf_pts) {
                            task.steps.push_back(GopFeedStep{j, jp});
                            new_owner[static_cast<size_t>(j)] = g;
                            task.min_pts = std::min(task.min_pts, jp);
                            task.max_pts = std::max(task.max_pts, jp);
                            if (pts_covered[static_cast<size_t>(jp)] != 0) {
                                partition_ok = false;
                            }
                            pts_covered[static_cast<size_t>(jp)] = 1;
                        } else {
                            task.steps.push_back(GopFeedStep{j, -1});
                        }
                    }
                }
            }
        }

        // Verify strict contiguous partition of [0..n-1] across GOPs before enabling multi-worker!
        if (partition_ok) {
            for (size_t p = 0; p < n; ++p) {
                if (pts_covered[p] == 0) {
                    partition_ok = false;
                    break;
                }
            }
        }
        if (partition_ok) {
            int64_t expected_next = 0;
            for (const auto& gop : new_gops) {
                if (gop.min_pts != expected_next || gop.max_pts < gop.min_pts) {
                    partition_ok = false;
                    break;
                }
                expected_next = gop.max_pts + 1;
            }
            if (expected_next != static_cast<int64_t>(n)) {
                partition_ok = false;
            }
        }

        if (!partition_ok) {
            // Non-contiguous GOP PTS partition (unusual container ordering): fall back cleanly
            // to AVAssetReader rather than running with inconsistent GOP ownership.
            if (prewarmed_session_0 != nullptr) {
                VTDecompressionSessionInvalidate(prewarmed_session_0);
                CFRelease(prewarmed_session_0);
                prewarmed_session_0 = nullptr;
            }
            release_fmts();
            mapped_file.close();
            return false;
        }

        // Choose optimal worker concurrency & bounded lookahead windows.
        size_t chosen_workers = 1u;
        int64_t chosen_window = std::max<int64_t>(prefetch_depth + 16, 24);
        int64_t chosen_metal_window = prefetch_depth;
        const bool is_av1 = (analysis.codec_fourcc == kCMVideoCodecType_AV1);
        const int64_t pixels =
            static_cast<int64_t>(analysis.info.width) * static_cast<int64_t>(analysis.info.height);

        int32_t est_out_w = 0;
        int32_t est_out_h = 0;
        cfg.resolve_dimensions(info.width, info.height, est_out_w, est_out_h);
        const size_t est_frame_bytes = cfg.frame_bytes(est_out_w, est_out_h);

        if (new_gops.size() >= 2u) {
            if (is_av1) {
                chosen_workers = std::min<size_t>(new_gops.size(), 4u);
                chosen_window = 96;
                if (est_frame_bytes <= 2u * 1024u * 1024u) {
                    chosen_metal_window = 56;
                }
            } else if (pixels >= 1920LL * 1080LL || (pixels >= 1280LL * 720LL && n >= 180u)) {
                // Scale concurrent VT sessions to Apple Silicon Media Engine count
                // (2 on Base/Pro, 4 on Max, 6 on Ultra) to saturate hardware decode pipelines.
                const size_t hw_workers = detect_hardware_stream_workers();
                chosen_workers = std::min<size_t>(new_gops.size(), hw_workers);
                if (est_frame_bytes <= 2u * 1024u * 1024u) {
                    // Preprocess lookahead frames eagerly on the otherwise-idle GPU!
                    // Releases 12 MB raw 4K IOSurfaces immediately (10x-40x lower RAM than staging
                    // raw CVPixelBuffers) and eliminates exposed Metal drain latency on lookahead GOPs.
                    chosen_window = 128;
                    const size_t pool_cap = DualGateBufferPool::shared().soft_max_slots();
                    const int64_t safe_pool_budget =
                        (pool_cap > 12u) ? static_cast<int64_t>(pool_cap - 12u) : prefetch_depth;
                    chosen_metal_window =
                        std::min<int64_t>(128, std::max<int64_t>(prefetch_depth, safe_pool_budget));
                } else {
                    // Large output tensors (e.g. 24 MB 4K RGB24 or 64 MB RGBA F32): keep only
                    // prefetch_depth output BufferSlots in DualGateBufferPool and cap raw YUV window.
                    const int64_t bytes_per_yuv_px = analysis.info.is_hdr_10bit ? 3LL : 2LL;
                    const int64_t approx_pb_bytes =
                        std::max<int64_t>(1, (pixels * bytes_per_yuv_px * 3) / 4);
                    const int64_t mem_cap_frames = (800LL * 1024LL * 1024LL) / approx_pb_bytes;
                    chosen_window = std::clamp<int64_t>(mem_cap_frames, 24, 68);
                    chosen_metal_window = prefetch_depth;
                }
            }
        }

        // Ensure chosen_window and chosen_metal_window stay strictly ordered within ring capacity.
        chosen_window = std::min<int64_t>(chosen_window, static_cast<int64_t>(kStreamRingSize) - 64);
        const int64_t eff_prefetch = std::min<int64_t>(prefetch_depth, chosen_window);
        chosen_metal_window = std::clamp<int64_t>(chosen_metal_window, eff_prefetch, chosen_window);

        format_descs = std::move(new_fmts);
        samples = std::move(table);
        pts_to_decode = std::move(pts_map);
        sample_owner_gop = std::move(new_owner);
        gops = std::move(new_gops);
        gops_partition_contiguous = partition_ok;
        direct_num_workers = chosen_workers;
        direct_max_window = chosen_window;
        direct_metal_window = chosen_metal_window;
        total_frames = static_cast<int64_t>(n);
        return true;
    }

    // -------------------------------------------------------------------------
    // Fallback AVAssetReader Implementation (preserved for edited / DV5 / remote files)
    // -------------------------------------------------------------------------
    void stop_producer_and_reader() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            stop_requested = true;
        }
        queue_cv.notify_all();

        if (producer_thread.joinable()) {
            producer_thread.join();
        }

        std::vector<uint64_t> tickets_to_wait;
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            tickets_to_wait.swap(pending_tickets);
            for (const auto& item : queue) {
                if (item.ticket != 0) {
                    tickets_to_wait.push_back(item.ticket);
                }
            }
            queue.clear();
            stop_requested = false;
            eof = false;
        }

        auto& processor = MetalProcessor::shared();
        for (uint64_t t : tickets_to_wait) {
            if (t != 0) {
                processor.wait_ticket(t);
            }
        }

        @autoreleasepool {
            if (reader != nil) {
                if (reader.status == AVAssetReaderStatusReading) {
                    [reader cancelReading];
                }
                reader = nil;
            }
            output = nil;
        }
    }

    bool start_reader_and_producer(CMTime reader_start_track_time,
                                   CMTime target_track_time,
                                   bool has_start_time) {
        @autoreleasepool {
            NSError* err = nil;
            AVAssetReader* new_reader = [AVAssetReader assetReaderWithAsset:asset error:&err];
            if (!new_reader || err != nil) {
                last_error = std::string("Failed to create AVAssetReader: ") +
                             (err && err.localizedDescription ? err.localizedDescription.UTF8String
                                                              : "unknown error");
                return false;
            }

            NSDictionary* pixel_attrs =
                detail::make_pixel_buffer_attributes(preferred_pixel_format);
            AVAssetReaderTrackOutput* new_output =
                [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track
                                                           outputSettings:pixel_attrs];
            if (!new_output) {
                last_error = "Failed to create AVAssetReaderTrackOutput";
                return false;
            }
            new_output.alwaysCopiesSampleData = NO;

            if (![new_reader canAddOutput:new_output]) {
                last_error = "AVAssetReader cannot add video track output";
                return false;
            }
            [new_reader addOutput:new_output];

            if (has_start_time && CMTIME_IS_VALID(reader_start_track_time)) {
                CMTime clamped_start = reader_start_track_time;
                if (CMTimeCompare(clamped_start, kCMTimeZero) < 0) {
                    clamped_start = kCMTimeZero;
                }
                if (CMTimeCompare(clamped_start, kCMTimeZero) > 0) {
                    new_reader.timeRange = CMTimeRangeMake(clamped_start, kCMTimePositiveInfinity);
                }
                min_output_pts = CMTIME_IS_VALID(target_track_time) ? target_track_time
                                                                    : clamped_start;
            } else {
                min_output_pts = kCMTimeInvalid;
            }

            if (![new_reader startReading]) {
                NSError* start_err = new_reader.error;
                last_error = std::string("AVAssetReader failed to start reading: ") +
                             (start_err && start_err.localizedDescription
                                  ? start_err.localizedDescription.UTF8String
                                  : "unknown error");
                return false;
            }

            reader = new_reader;
            output = new_output;
        }

        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            queue.clear();
            pending_tickets.clear();
            stop_requested = false;
            eof = false;
        }

        producer_thread = std::thread([this]() { producer_loop(); });
        return true;
    }

    void producer_loop() {
        auto& processor = MetalProcessor::shared();
        auto& pool = DualGateBufferPool::shared();
        CMTime trim_pts = min_output_pts;

        while (true) {
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                queue_cv.wait(lock, [this]() {
                    return stop_requested ||
                           queue.size() < static_cast<size_t>(prefetch_depth);
                });
                if (stop_requested) {
                    break;
                }
            }

            @autoreleasepool {
                CMSampleBufferRef sbuf = [output copyNextSampleBuffer];
                if (sbuf == nullptr) {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (reader != nil && reader.status == AVAssetReaderStatusFailed) {
                        NSError* err = reader.error;
                        last_error = std::string("AVAssetReader failed while decoding: ") +
                                     (err && err.localizedDescription
                                          ? err.localizedDescription.UTF8String
                                          : "unknown error");
                    }
                    eof = true;
                    queue_cv.notify_all();
                    break;
                }

                if (CMTIME_IS_VALID(trim_pts)) {
                    CMTime sample_pts = CMSampleBufferGetOutputPresentationTimeStamp(sbuf);
                    if (!CMTIME_IS_VALID(sample_pts)) {
                        sample_pts = CMSampleBufferGetPresentationTimeStamp(sbuf);
                    }
                    if (CMTIME_IS_VALID(sample_pts)) {
                        double behind_sec = CMTimeGetSeconds(CMTimeSubtract(trim_pts, sample_pts));
                        if (behind_sec > 1e-4) {
                            CFRelease(sbuf);
                            continue;
                        }
                        trim_pts = kCMTimeInvalid;
                    }
                }

                CVImageBufferRef pb = CMSampleBufferGetImageBuffer(sbuf);
                if (pb == nullptr) {
                    CFRelease(sbuf);
                    continue;
                }

                CGRect clean_rect = CVImageBufferGetCleanRect(pb);
                int32_t src_w =
                    (clean_rect.size.width > 0.0)
                        ? static_cast<int32_t>(std::lround(clean_rect.size.width))
                        : static_cast<int32_t>(CVPixelBufferGetWidth(pb));
                int32_t src_h =
                    (clean_rect.size.height > 0.0)
                        ? static_cast<int32_t>(std::lround(clean_rect.size.height))
                        : static_cast<int32_t>(CVPixelBufferGetHeight(pb));

                const bool swap_wh = (cfg.rotation == 90 || cfg.rotation == 270);
                const int32_t oriented_w = swap_wh ? src_h : src_w;
                const int32_t oriented_h = swap_wh ? src_w : src_h;

                int32_t out_w = 0;
                int32_t out_h = 0;
                cfg.resolve_dimensions(oriented_w, oriented_h, out_w, out_h);

                PreprocessConfig frame_cfg = cfg;
                frame_cfg.width = out_w;
                frame_cfg.height = out_h;
                size_t frame_bytes = frame_cfg.frame_bytes(out_w, out_h);

                std::shared_ptr<BufferSlot> slot = pool.acquire(frame_bytes);
                if (!slot) {
                    CFRelease(sbuf);
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    last_error = "Failed to acquire BufferSlot from DualGateBufferPool";
                    eof = true;
                    queue_cv.notify_all();
                    break;
                }

                detail::patch_guessed_color_attachments(
                    pb, explicit_ycbcr_matrix, explicit_color_primaries,
                    explicit_transfer_function);

                uint64_t ticket = processor.enqueue_frame(
                    pb, frame_cfg, slot, /*dst_elem_offset=*/0, sbuf);
                CFRelease(sbuf);

                if (ticket == 0) {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    last_error = "MetalProcessor::enqueue_frame failed";
                    eof = true;
                    queue_cv.notify_all();
                    break;
                }

                TensorDesc desc = TensorDesc::make_frame(
                    out_h, out_w, frame_cfg.format, frame_cfg.dtype, frame_cfg.layout,
                    Device::METAL);

                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    pending_tickets.push_back(ticket);
                    if (stop_requested) {
                        break;
                    }
                    queue.push_back(PrefetchedFrame{std::move(slot), std::move(desc), ticket});
                }
                queue_cv.notify_one();
            }
        }
    }

    // -------------------------------------------------------------------------
    // Public Operations (open / read_next / seek_frame / close)
    // -------------------------------------------------------------------------
    bool open(const std::string& path,
              const PreprocessConfig& in_cfg,
              int32_t in_prefetch_depth) {
        close();
        last_error.clear();

        init_videotoolbox_once();
        if (!MetalProcessor::shared().init()) {
            last_error = "Failed to initialize MetalProcessor";
            return false;
        }

        @autoreleasepool {
            NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
            if (!ns_path || ![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
                last_error = "Video file not found: " + path;
                return false;
            }

            NSURL* url = [NSURL fileURLWithPath:ns_path];
            NSDictionary* opts = @{AVURLAssetPreferPreciseDurationAndTimingKey : @YES};
            AVURLAsset* new_asset = [AVURLAsset URLAssetWithURL:url options:opts];
            if (!new_asset) {
                last_error = "Failed to open AVURLAsset: " + path;
                return false;
            }

            std::string track_err;
            AVAssetTrack* new_track = detail::load_first_video_track(new_asset, track_err);
            if (!new_track) {
                last_error = track_err;
                return false;
            }

            // Defer O(N) AVSampleCursor frame count when trying Direct VT (which scans samples once).
            detail::TrackFormatAnalysis analysis =
                detail::analyze_video_track(new_asset, new_track, 0);

            asset = new_asset;
            track = new_track;
            info = analysis.info;
            const bool track_swapped = (analysis.info.rotation == 90 || analysis.info.rotation == 270);
            const int32_t raw_w = track_swapped ? analysis.info.height : analysis.info.width;
            const int32_t raw_h = track_swapped ? analysis.info.width : analysis.info.height;
            const int32_t eff_rot = in_cfg.effective_rotation(analysis.info.rotation);
            const bool eff_swapped = (eff_rot == 90 || eff_rot == 270);
            info.width = eff_swapped ? raw_h : raw_w;
            info.height = eff_swapped ? raw_w : raw_h;
            preferred_pixel_format = analysis.preferred_pixel_format;
            explicit_ycbcr_matrix = analysis.explicit_ycbcr_matrix;
            explicit_color_primaries = analysis.explicit_color_primaries;
            explicit_transfer_function = analysis.explicit_transfer_function;
            cfg = in_cfg;
            cfg.rotation = eff_rot;
            prefetch_depth = std::max<int32_t>(1, in_prefetch_depth);
            current_frame_idx.store(0, std::memory_order_release);

            if (try_init_direct_vt(path, url, new_track, analysis)) {
                info.frame_count = total_frames;
                if (info.fps <= 0.0 && info.frame_count > 0 && info.duration_sec > 0.0) {
                    info.fps = static_cast<double>(info.frame_count) / info.duration_sec;
                }
                use_direct_vt = true;
                start_direct_workers(0);
                opened = true;
                return true;
            }

            // Fallback path: compute exact edited frame count (honoring elst edit lists).
            const int64_t edited_frames = count_edited_track_frames(new_track);
            if (edited_frames > 0) {
                info.frame_count = edited_frames;
                if (info.fps <= 0.0 && info.duration_sec > 0.0) {
                    info.fps = static_cast<double>(info.frame_count) / info.duration_sec;
                }
            }
        }

        use_direct_vt = false;
        if (!start_reader_and_producer(kCMTimeInvalid, kCMTimeInvalid, false)) {
            close();
            return false;
        }

        opened = true;
        return true;
    }

    bool read_next(std::shared_ptr<BufferSlot>& out_slot, TensorDesc& out_desc) {
        if (!opened) {
            return false;
        }
        if (use_direct_vt) {
            return read_next_direct(out_slot, out_desc);
        }

        PrefetchedFrame item;
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            queue_cv.wait(lock, [this]() {
                return !queue.empty() || eof || stop_requested;
            });
            if (queue.empty()) {
                return false;
            }
            item = std::move(queue.front());
            queue.pop_front();
        }
        queue_cv.notify_one();

        MetalProcessor::shared().wait_ticket(item.ticket);
        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            auto it = std::find(pending_tickets.begin(), pending_tickets.end(), item.ticket);
            if (it != pending_tickets.end()) {
                pending_tickets.erase(it);
            }
        }

        out_slot = std::move(item.slot);
        out_desc = std::move(item.desc);
        current_frame_idx.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }

    bool seek_frame(int64_t frame_idx) {
        if (!opened || !asset || !track) {
            last_error = "StreamDecoder is not opened";
            return false;
        }
        if (frame_idx < 0) {
            last_error = "seek_frame index cannot be negative";
            return false;
        }
        if (info.frame_count > 0 && frame_idx >= info.frame_count) {
            last_error = "seek_frame index out of range";
            return false;
        }

        if (use_direct_vt) {
            if (frame_idx >= total_frames) {
                last_error = "seek_frame index out of range";
                return false;
            }
            stop_direct_workers();
            last_error.clear();
            start_direct_workers(frame_idx);
            current_frame_idx.store(frame_idx, std::memory_order_release);
            return true;
        }

        stop_producer_and_reader();
        last_error.clear();

        if (frame_idx == 0) {
            if (!start_reader_and_producer(kCMTimeInvalid, kCMTimeInvalid, false)) {
                std::lock_guard<std::mutex> lock(queue_mutex);
                eof = true;
                queue_cv.notify_all();
                return false;
            }
            current_frame_idx.store(0, std::memory_order_release);
            return true;
        }

        CMTime keyframe_track_time = kCMTimeInvalid;
        CMTime target_track_time = kCMTimeInvalid;
        @autoreleasepool {
            if (locate_edited_frame_times(
                    track, frame_idx, keyframe_track_time, target_track_time)) {
                // Resolved exact edit-list-aware target & preceding keyframe track times.
            } else if ([track makeSampleCursorAtFirstSampleInDecodeOrder] != nil) {
                last_error = "seek_frame index exceeds track sample count";
                std::lock_guard<std::mutex> lock(queue_mutex);
                eof = true;
                queue_cv.notify_all();
                return false;
            } else if (info.fps > 0.0) {
                double target_sec = static_cast<double>(frame_idx) / info.fps;
                target_track_time = CMTimeMakeWithSeconds(target_sec, 60000);
                keyframe_track_time = target_track_time;
            } else {
                last_error = "Unable to compute seek timestamp for track";
                std::lock_guard<std::mutex> lock(queue_mutex);
                eof = true;
                queue_cv.notify_all();
                return false;
            }
        }

        if (!start_reader_and_producer(keyframe_track_time, target_track_time, true)) {
            std::lock_guard<std::mutex> lock(queue_mutex);
            eof = true;
            queue_cv.notify_all();
            return false;
        }

        current_frame_idx.store(frame_idx, std::memory_order_release);
        return true;
    }

    void close() {
        if (use_direct_vt) {
            stop_direct_workers();
            if (prewarmed_session_0 != nullptr) {
                VTDecompressionSessionInvalidate(prewarmed_session_0);
                CFRelease(prewarmed_session_0);
                prewarmed_session_0 = nullptr;
            }
            mapped_file.close();
            for (auto fd : format_descs) {
                if (fd != nullptr) {
                    CFRelease(fd);
                }
            }
            format_descs.clear();
            samples.clear();
            pts_to_decode.clear();
            sample_owner_gop.clear();
            gops.clear();
            gop_done.clear();
            gop_max_delivered_pts.clear();
            gops_partition_contiguous = false;
            total_frames = 0;
            use_direct_vt = false;
        } else {
            stop_producer_and_reader();
        }
        @autoreleasepool {
            track = nil;
            asset = nil;
        }
        opened = false;
        current_frame_idx.store(0, std::memory_order_release);
        info = VideoInfo{};
    }
};

StreamDecoder::StreamDecoder() : impl_(std::make_unique<Impl>()) {}
StreamDecoder::~StreamDecoder() = default;
StreamDecoder::StreamDecoder(StreamDecoder&&) noexcept = default;
StreamDecoder& StreamDecoder::operator=(StreamDecoder&&) noexcept = default;

bool StreamDecoder::open(const std::string& path,
                         const PreprocessConfig& cfg,
                         int32_t prefetch_depth) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->open(path, cfg, prefetch_depth);
}

const VideoInfo& StreamDecoder::info() const {
    return impl_ ? impl_->info : empty_video_info();
}

const PreprocessConfig& StreamDecoder::config() const {
    return impl_ ? impl_->cfg : empty_config();
}

bool StreamDecoder::read_next(std::shared_ptr<BufferSlot>& out_slot, TensorDesc& out_desc) {
    if (!impl_) return false;
    return impl_->read_next(out_slot, out_desc);
}

bool StreamDecoder::seek_frame(int64_t frame_idx) {
    if (!impl_) return false;
    return impl_->seek_frame(frame_idx);
}

int64_t StreamDecoder::current_frame_index() const noexcept {
    return impl_ ? impl_->current_frame_idx.load(std::memory_order_acquire) : 0;
}

void StreamDecoder::close() {
    if (impl_) {
        impl_->close();
    }
}

bool StreamDecoder::is_opened() const noexcept {
    return impl_ && impl_->opened;
}

const std::string& StreamDecoder::last_error() const noexcept {
    return impl_ ? impl_->last_error : empty_string();
}

}  // namespace metalcv
