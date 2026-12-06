#pragma once

#import <AVFoundation/AVFoundation.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "metalcv/types.hpp"

namespace metalcv {
namespace detail {

// Detect Apple Silicon hardware Media Engine count via CPU brand string:
//   - Base / Pro: 1 Media Engine
//   - Max:        2 Media Engines
//   - Ultra:      4 Media Engines
inline size_t detect_hardware_media_engines() noexcept {
    static const size_t kEngines = []() -> size_t {
        char brand[256]{};
        size_t len = sizeof(brand) - 1u;
        if (::sysctlbyname("machdep.cpu.brand_string", brand, &len, nullptr, 0) == 0) {
            brand[len] = '\0';
            if (std::strstr(brand, "Ultra") != nullptr) {
                return 4u;
            }
            if (std::strstr(brand, "Max") != nullptr) {
                return 2u;
            }
        }
        return 1u;
    }();
    return kEngines;
}

struct TrackFormatAnalysis {
    VideoInfo info;
    OSType preferred_pixel_format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    FourCharCode codec_fourcc = 0;
    bool is_dolby_vision_profile5 = false;
    bool is_full_range = false;
    bool is_h264 = false;
    bool is_hevc = false;
    int nal_length_size = 4;
    CFStringRef explicit_ycbcr_matrix = nullptr;
    CFStringRef explicit_color_primaries = nullptr;
    CFStringRef explicit_transfer_function = nullptr;
};

void patch_guessed_color_attachments(CVImageBufferRef pb,
                                     CFStringRef explicit_ycbcr_matrix,
                                     CFStringRef explicit_color_primaries,
                                     CFStringRef explicit_transfer_function);

AVAssetTrack* load_first_video_track(AVAsset* asset, std::string& out_error);
NSDictionary* make_pixel_buffer_attributes(OSType pixel_format);
CMTime map_sample_pts_to_track_time(AVAssetTrack* track, CMTime sample_pts);
TrackFormatAnalysis analyze_video_track(AVAsset* asset,
                                        AVAssetTrack* track,
                                        int64_t exact_frame_count_override);

// -----------------------------------------------------------------------------
// Shared Edit-List (elst / AVAssetTrack.segments) Visible Timeline Helpers
// -----------------------------------------------------------------------------
struct VisibleFrameEntry {
    int64_t decode_idx = 0;  // index into raw decode-order sample table
    double pts_sec = 0.0;    // edited track presentation start time in seconds
    double end_sec = 0.0;    // edited track presentation end time in seconds (>= pts_sec)
};

inline bool sample_overlaps_edit_source(CMTime pts,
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

// Build the visible frame sequence (mapping user frame index -> raw decode_idx + exact
// presentation [pts_sec, end_sec] on the edited track timeline) from raw presentation-sorted
// sample indices and AVAssetTrack.segments.
//
// Preserves full raw decode tables in the caller so frames before an edit's src.start remain
// available as keyframe/GOP/RPS references while being hidden from user-facing indices.
template <typename GetTimingFn>
inline std::vector<VisibleFrameEntry> build_visible_frames(
    AVAssetTrack* track,
    const std::vector<int64_t>& raw_pts_order,
    GetTimingFn&& get_timing,
    double fallback_fps = 0.0) {
    std::vector<VisibleFrameEntry> out;
    if (raw_pts_order.empty()) {
        return out;
    }

    auto emit_all_unmapped = [&]() {
        out.reserve(out.size() + raw_pts_order.size());
        for (int64_t d : raw_pts_order) {
            auto [p, dur] = get_timing(d);
            const double start_sec = CMTIME_IS_NUMERIC(p) ? CMTimeGetSeconds(p) : 0.0;
            const double dur_sec =
                (CMTIME_IS_NUMERIC(dur) && CMTimeGetSeconds(dur) > 0.0) ? CMTimeGetSeconds(dur) : 0.0;
            out.push_back(VisibleFrameEntry{d, start_sec, start_sec + dur_sec});
        }
    };

    NSArray<AVAssetTrackSegment*>* segs = track ? track.segments : nil;
    if (!segs || segs.count == 0) {
        emit_all_unmapped();
    } else {
        out.reserve(raw_pts_order.size());
        for (AVAssetTrackSegment* seg in segs) {
            if (seg.empty) {
                continue;
            }
            CMTimeRange src = seg.timeMapping.source;
            CMTimeRange dst = seg.timeMapping.target;
            if (CMTIMERANGE_IS_INVALID(src) || !CMTIME_IS_NUMERIC(src.start) ||
                !CMTIME_IS_NUMERIC(src.duration)) {
                emit_all_unmapped();
                continue;
            }
            const CMTime src_end = CMTimeAdd(src.start, src.duration);
            const double src_end_sec = CMTimeGetSeconds(src_end);
            const bool has_dst = !CMTIMERANGE_IS_INVALID(dst) && CMTIME_IS_NUMERIC(dst.start) &&
                                 CMTIME_IS_NUMERIC(dst.duration) &&
                                 CMTimeCompare(src.duration, kCMTimeZero) > 0;

            auto it = std::lower_bound(
                raw_pts_order.begin(),
                raw_pts_order.end(),
                src.start,
                [&](int64_t d, CMTime target) {
                    auto [p, dur] = get_timing(d);
                    (void)dur;
                    return CMTIME_IS_NUMERIC(p) && CMTimeCompare(p, target) < 0;
                });

            // Step back if immediately preceding sample's duration overlaps src.start.
            while (it != raw_pts_order.begin()) {
                auto prev = std::prev(it);
                auto [p, dur] = get_timing(*prev);
                if (sample_overlaps_edit_source(p, dur, src.start, src_end)) {
                    it = prev;
                } else {
                    break;
                }
            }

            for (; it != raw_pts_order.end(); ++it) {
                const int64_t d = *it;
                auto [p, dur] = get_timing(d);
                if (CMTIME_IS_NUMERIC(p) && CMTimeGetSeconds(p) >= src_end_sec - 1e-4) {
                    break;
                }
                if (!sample_overlaps_edit_source(p, dur, src.start, src_end)) {
                    continue;
                }

                CMTime s_start = p;
                if (CMTIME_IS_NUMERIC(p) && CMTimeCompare(p, src.start) < 0) {
                    s_start = src.start;
                }
                const bool has_dur = CMTIME_IS_NUMERIC(dur) && CMTimeCompare(dur, kCMTimeZero) > 0;
                CMTime s_end = (has_dur && CMTIME_IS_NUMERIC(p)) ? CMTimeAdd(p, dur) : s_start;
                if (has_dur && CMTIME_IS_NUMERIC(s_end) && CMTimeCompare(s_end, src_end) > 0) {
                    s_end = src_end;
                }
                if (CMTIME_IS_NUMERIC(s_start) && CMTIME_IS_NUMERIC(s_end) &&
                    CMTimeCompare(s_end, s_start) < 0) {
                    s_end = s_start;
                }

                double start_sec = CMTIME_IS_NUMERIC(s_start) ? CMTimeGetSeconds(s_start) : 0.0;
                double end_sec = CMTIME_IS_NUMERIC(s_end) ? CMTimeGetSeconds(s_end) : start_sec;
                if (has_dst && CMTIME_IS_NUMERIC(s_start)) {
                    CMTime mapped_start = CMTimeMapTimeFromRangeToRange(s_start, src, dst);
                    if (CMTIME_IS_NUMERIC(mapped_start)) {
                        start_sec = CMTimeGetSeconds(mapped_start);
                    }
                    if (CMTIME_IS_NUMERIC(s_end)) {
                        CMTime mapped_end = CMTimeMapTimeFromRangeToRange(s_end, src, dst);
                        if (CMTIME_IS_NUMERIC(mapped_end)) {
                            end_sec = CMTimeGetSeconds(mapped_end);
                        }
                    }
                }
                if (end_sec < start_sec) {
                    end_sec = start_sec;
                }
                out.push_back(VisibleFrameEntry{d, start_sec, end_sec});
            }
        }
    }

    // Fill any missing/zero sample durations from neighboring frame start times or fallback FPS.
    const double fallback_dur = (fallback_fps > 0.0) ? (1.0 / fallback_fps) : 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i].end_sec <= out[i].pts_sec) {
            if (i + 1u < out.size() && out[i + 1u].pts_sec > out[i].pts_sec) {
                out[i].end_sec = out[i + 1u].pts_sec;
            } else if (i > 0u && out[i - 1u].end_sec > out[i - 1u].pts_sec) {
                out[i].end_sec = out[i].pts_sec + (out[i - 1u].end_sec - out[i - 1u].pts_sec);
            } else if (fallback_dur > 0.0) {
                out[i].end_sec = out[i].pts_sec + fallback_dur;
            }
        }
    }
    return out;
}

// Resolve a target presentation timestamp in milliseconds to a 0-based visible frame index.
// Returns -1 if `timestamps` is empty, `msec` is negative/non-finite, or `msec` is past EOF.
inline int64_t find_frame_index_for_msec(
    const std::vector<std::pair<double, double>>& timestamps,
    double msec) noexcept {
    if (timestamps.empty() || !std::isfinite(msec) || msec < 0.0) {
        return -1;
    }
    const double target_sec = msec / 1000.0;
    constexpr double kEps = 1e-4;
    const double last_end = timestamps.back().second;
    if (last_end > timestamps.back().first && target_sec > last_end + 1e-3) {
        return -1;
    }
    if (target_sec <= timestamps.front().first + kEps) {
        return 0;
    }
    auto it = std::upper_bound(
        timestamps.begin(),
        timestamps.end(),
        target_sec + kEps,
        [](double t, const std::pair<double, double>& entry) { return t < entry.first; });
    if (it == timestamps.begin()) {
        return 0;
    }
    return static_cast<int64_t>(std::distance(timestamps.begin(), it) - 1);
}

// -----------------------------------------------------------------------------
// RAII read-only mmap wrapper for zero-copy, thread-safe bitstream access.
// -----------------------------------------------------------------------------
struct MappedFile {
    const uint8_t* data = nullptr;
    size_t size = 0;
    int fd = -1;

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    ~MappedFile() { close(); }

    bool open(const std::string& path) noexcept {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            fd = -1;
            return false;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            return false;
        }
        data = static_cast<const uint8_t*>(p);
        size = sz;
        return true;
    }

    void close() noexcept {
        if (data != nullptr && size > 0) {
            ::munmap(const_cast<uint8_t*>(data), size);
        }
        data = nullptr;
        size = 0;
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    bool valid() const noexcept { return data != nullptr && size > 0; }
};

inline uint64_t read_big_endian_uint(const uint8_t* ptr, int byte_count) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < byte_count; ++i) {
        v = (v << 8) | static_cast<uint64_t>(ptr[i]);
    }
    return v;
}

// -----------------------------------------------------------------------------
// Zero-copy CMSampleBuffer creation directly from mmap'd memory.
// Caller MUST guarantee MappedFile outlives all VideoToolbox async decodes!
// -----------------------------------------------------------------------------
inline CMSampleBufferRef create_mmap_sample_buffer(const uint8_t* ptr,
                                                   size_t length,
                                                   CMFormatDescriptionRef fmt_desc,
                                                   CMTime pts,
                                                   CMTime dts,
                                                   CMTime duration) noexcept {
    if (!ptr || length == 0 || !fmt_desc) {
        return nullptr;
    }
    CMBlockBufferRef block = nullptr;
    OSStatus st = CMBlockBufferCreateWithMemoryBlock(
        kCFAllocatorDefault,
        const_cast<uint8_t*>(ptr),
        length,
        kCFAllocatorNull,
        nullptr,
        0,
        length,
        0,
        &block);
    if (st != kCMBlockBufferNoErr || !block) {
        return nullptr;
    }

    CMSampleTimingInfo timing{duration, pts, dts};
    size_t sample_size = length;
    CMSampleBufferRef sbuf = nullptr;
    st = CMSampleBufferCreateReady(
        kCFAllocatorDefault,
        block,
        fmt_desc,
        1,
        1,
        &timing,
        1,
        &sample_size,
        &sbuf);
    CFRelease(block);
    if (st != noErr || !sbuf) {
        if (sbuf) CFRelease(sbuf);
        return nullptr;
    }
    return sbuf;
}

// -----------------------------------------------------------------------------
// Fast H.264 / HEVC NAL non-reference inspection directly from memory pointer.
// -----------------------------------------------------------------------------
inline bool inspect_mem_nal_is_nonref(const uint8_t* data,
                                      size_t length,
                                      int nal_length_size,
                                      bool is_h264,
                                      bool is_hevc) noexcept {
    if (!data || length <= static_cast<size_t>(nal_length_size) ||
        nal_length_size < 1 || nal_length_size > 4) {
        return false;
    }

    size_t pos = 0;
    bool found_vcl = false;
    constexpr int kMaxNalUnitsToScan = 64;

    for (int iter = 0; iter < kMaxNalUnitsToScan && pos + static_cast<size_t>(nal_length_size) + 1 <= length;
         ++iter) {
        const uint64_t nal_len = read_big_endian_uint(data + pos, nal_length_size);
        if (nal_len == 0 || pos + static_cast<size_t>(nal_length_size) + nal_len > length) {
            return false;
        }
        const uint8_t nal_byte = data[pos + static_cast<size_t>(nal_length_size)];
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

// -----------------------------------------------------------------------------
// ITU-T H.265 (HEVC) SPS / PPS / Slice-Header Reference Picture Set (RPS) Parser
//
// Enables exact per-GOP dependency DAG construction even when encoders such as
// Apple hevc_videotoolbox mark leaf B-frames as TRAIL_R (nal_type=1), AND prunes
// intermediate B-pyramid reference frames not needed by requested batch targets!
// -----------------------------------------------------------------------------
class RbspBitReader {
public:
    void init_from_nal_payload(const uint8_t* payload, size_t len, size_t max_rbsp_bytes) {
        rbsp_.clear();
        const size_t cap = std::min(len, max_rbsp_bytes);
        rbsp_.reserve(cap);
        int zero_run = 0;
        for (size_t i = 0; i < len && rbsp_.size() < max_rbsp_bytes; ++i) {
            const uint8_t b = payload[i];
            if (zero_run == 2 && b == 0x03u) {
                zero_run = 0;
                continue;
            }
            rbsp_.push_back(b);
            zero_run = (b == 0u) ? (zero_run + 1) : 0;
        }
        bit_pos_ = 0;
        overflow_ = false;
    }

    bool ok() const noexcept { return !overflow_ && bit_pos_ <= rbsp_.size() * 8u; }

    uint32_t read_bits(int n) noexcept {
        if (n <= 0) return 0u;
        if (n > 32 || bit_pos_ + static_cast<size_t>(n) > rbsp_.size() * 8u) {
            overflow_ = true;
            return 0u;
        }
        uint32_t val = 0u;
        for (int i = 0; i < n; ++i) {
            const uint8_t bit = (rbsp_[bit_pos_ >> 3] >> (7u - (bit_pos_ & 7u))) & 1u;
            val = (val << 1) | bit;
            ++bit_pos_;
        }
        return val;
    }

    void skip_bits(int n) noexcept {
        if (n <= 0) return;
        if (bit_pos_ + static_cast<size_t>(n) > rbsp_.size() * 8u) {
            overflow_ = true;
            bit_pos_ = rbsp_.size() * 8u;
            return;
        }
        bit_pos_ += static_cast<size_t>(n);
    }

    uint32_t read_ue() noexcept {
        int zeros = 0;
        while (!overflow_ && bit_pos_ < rbsp_.size() * 8u) {
            if (read_bits(1) != 0u) {
                break;
            }
            ++zeros;
            if (zeros > 31) {
                overflow_ = true;
                return 0u;
            }
        }
        if (overflow_) return 0u;
        if (zeros == 0) return 0u;
        return ((1u << zeros) - 1u) + read_bits(zeros);
    }

    int32_t read_se() noexcept {
        const uint32_t v = read_ue();
        return (v & 1u) ? static_cast<int32_t>((v + 1u) >> 1)
                        : -static_cast<int32_t>(v >> 1);
    }

private:
    std::vector<uint8_t> rbsp_;
    size_t bit_pos_ = 0;
    bool overflow_ = false;
};

struct HevcShortTermRps {
    std::vector<int32_t> delta_poc;
    std::vector<uint8_t> used;

    bool operator==(const HevcShortTermRps& o) const noexcept {
        return delta_poc == o.delta_poc && used == o.used;
    }
    bool operator!=(const HevcShortTermRps& o) const noexcept { return !(*this == o); }
};

struct HevcSps {
    bool valid = false;
    uint32_t sps_id = 0;
    uint32_t max_sub_layers_minus1 = 0;
    uint32_t separate_colour_plane_flag = 0;
    uint32_t log2_max_pic_order_cnt_lsb = 8;
    bool long_term_ref_pics_present_flag = false;
    uint32_t num_long_term_ref_pics_sps = 0;
    std::vector<HevcShortTermRps> st_rps;
};

struct HevcPps {
    bool valid = false;
    uint32_t pps_id = 0;
    uint32_t sps_id = 0;
    bool dependent_slice_segments_enabled_flag = false;
    bool output_flag_present_flag = false;
    uint32_t num_extra_slice_header_bits = 0;
};

struct HevcParamSets {
    std::unordered_map<uint32_t, HevcSps> sps;
    std::unordered_map<uint32_t, HevcPps> pps;
    std::vector<std::vector<uint8_t>> raw_ps_nals;

    bool valid() const noexcept { return !sps.empty() && !pps.empty(); }

    bool matches_raw_ps(const uint8_t* nal, size_t len) const noexcept {
        if (!nal || len == 0u) return false;
        for (const auto& stored : raw_ps_nals) {
            if (stored.size() == len && std::memcmp(stored.data(), nal, len) == 0) {
                return true;
            }
        }
        return false;
    }
};

struct HevcSampleRps {
    bool valid = false;
    bool is_idr = false;
    bool is_bla = false;
    bool is_cra = false;
    bool is_leading = false;
    bool is_sublayer_nonref = false;
    bool has_long_term = false;
    bool has_inband_ps = false;
    bool has_modified_inband_ps = false;
    uint8_t nal_type = 0;
    uint8_t temporal_id = 0;
    uint32_t log2_max_poc_lsb = 8;
    int32_t poc_lsb = 0;
    HevcShortTermRps rps;
};

// Fast check whether an HEVC sample's first VCL NAL unit is an IDR (IDR_W_RADL=19 or IDR_N_LP=20).
// Leading pictures following an IDR are strictly RADL (never reference prior GOPs).
inline bool inspect_mem_hevc_is_idr(const uint8_t* data,
                                    size_t length,
                                    int nal_length_size) noexcept {
    if (!data || length <= static_cast<size_t>(nal_length_size) + 1u ||
        nal_length_size < 1 || nal_length_size > 4) {
        return false;
    }
    size_t pos = 0;
    constexpr int kMaxNalUnitsToScan = 64;
    for (int iter = 0;
         iter < kMaxNalUnitsToScan && pos + static_cast<size_t>(nal_length_size) + 2u <= length;
         ++iter) {
        const uint64_t nal_len = read_big_endian_uint(data + pos, nal_length_size);
        if (nal_len < 2u || pos + static_cast<size_t>(nal_length_size) + nal_len > length) {
            return false;
        }
        const uint8_t nal_byte = data[pos + static_cast<size_t>(nal_length_size)];
        const uint8_t nt = (nal_byte >> 1) & 0x3Fu;
        if (nt <= 31u) {
            return (nt == 19u || nt == 20u);
        }
        pos += static_cast<size_t>(nal_length_size) + static_cast<size_t>(nal_len);
    }
    return false;
}

inline bool parse_hevc_st_rps(RbspBitReader& br,
                              const std::vector<HevcShortTermRps>& prev_sets,
                              size_t st_rps_idx,
                              size_t num_st_rps_sps,
                              HevcShortTermRps& out) {
    bool inter_pred = false;
    if (st_rps_idx != 0u) {
        inter_pred = (br.read_bits(1) != 0u);
    }
    if (!br.ok()) return false;

    if (inter_pred) {
        uint32_t delta_idx_minus1 = 0u;
        if (st_rps_idx == num_st_rps_sps) {
            delta_idx_minus1 = br.read_ue();
        }
        const uint32_t delta_rps_sign = br.read_bits(1);
        const uint32_t abs_delta_rps_minus1 = br.read_ue();
        if (!br.ok() || delta_idx_minus1 >= st_rps_idx || abs_delta_rps_minus1 > 32767u) {
            return false;
        }
        const size_t ref_idx = st_rps_idx - (static_cast<size_t>(delta_idx_minus1) + 1u);
        if (ref_idx >= prev_sets.size()) {
            return false;
        }
        const auto& ref = prev_sets[ref_idx];
        const int32_t delta_rps = (1 - 2 * static_cast<int32_t>(delta_rps_sign)) *
                                  static_cast<int32_t>(abs_delta_rps_minus1 + 1u);

        std::vector<int32_t> neg_dp;
        std::vector<uint8_t> neg_u;
        std::vector<int32_t> pos_dp;
        std::vector<uint8_t> pos_u;
        const size_t num_delta_pocs = ref.delta_poc.size();
        for (size_t j = 0; j <= num_delta_pocs; ++j) {
            const uint32_t used_flag = br.read_bits(1);
            uint32_t use_delta = 1u;
            if (!used_flag) {
                use_delta = br.read_bits(1);
            }
            if (!br.ok()) return false;
            if (used_flag || use_delta) {
                const int64_t ref_dp = (j < num_delta_pocs) ? static_cast<int64_t>(ref.delta_poc[j]) : 0;
                const int64_t dpoc64 = ref_dp + static_cast<int64_t>(delta_rps);
                if (dpoc64 < -65536 || dpoc64 > 65536) {
                    return false;
                }
                const int32_t dpoc = static_cast<int32_t>(dpoc64);
                if (dpoc < 0) {
                    neg_dp.push_back(dpoc);
                    neg_u.push_back(used_flag ? 1u : 0u);
                } else if (dpoc > 0) {
                    pos_dp.push_back(dpoc);
                    pos_u.push_back(used_flag ? 1u : 0u);
                }
            }
        }
        if (neg_dp.size() + pos_dp.size() > 16u) {
            return false;
        }
        std::vector<size_t> ni(neg_dp.size());
        std::vector<size_t> pi(pos_dp.size());
        std::iota(ni.begin(), ni.end(), size_t{0});
        std::iota(pi.begin(), pi.end(), size_t{0});
        std::sort(ni.begin(), ni.end(), [&](size_t a, size_t b) { return neg_dp[a] > neg_dp[b]; });
        std::sort(pi.begin(), pi.end(), [&](size_t a, size_t b) { return pos_dp[a] < pos_dp[b]; });

        out.delta_poc.clear();
        out.used.clear();
        out.delta_poc.reserve(ni.size() + pi.size());
        out.used.reserve(ni.size() + pi.size());
        for (size_t idx : ni) {
            out.delta_poc.push_back(neg_dp[idx]);
            out.used.push_back(neg_u[idx]);
        }
        for (size_t idx : pi) {
            out.delta_poc.push_back(pos_dp[idx]);
            out.used.push_back(pos_u[idx]);
        }
        return true;
    }

    const uint32_t num_neg = br.read_ue();
    const uint32_t num_pos = br.read_ue();
    if (!br.ok() || num_neg > 16u || num_pos > 16u || num_neg + num_pos > 16u) {
        return false;
    }
    out.delta_poc.clear();
    out.used.clear();
    out.delta_poc.reserve(num_neg + num_pos);
    out.used.reserve(num_neg + num_pos);

    int32_t prev = 0;
    for (uint32_t i = 0; i < num_neg; ++i) {
        const uint32_t dm1 = br.read_ue();
        const uint32_t u = br.read_bits(1);
        if (!br.ok() || dm1 > 32767u) return false;
        prev -= static_cast<int32_t>(dm1 + 1u);
        out.delta_poc.push_back(prev);
        out.used.push_back(u ? 1u : 0u);
    }
    prev = 0;
    for (uint32_t i = 0; i < num_pos; ++i) {
        const uint32_t dm1 = br.read_ue();
        const uint32_t u = br.read_bits(1);
        if (!br.ok() || dm1 > 32767u) return false;
        prev += static_cast<int32_t>(dm1 + 1u);
        out.delta_poc.push_back(prev);
        out.used.push_back(u ? 1u : 0u);
    }
    return br.ok();
}

inline bool parse_hevc_sps(const uint8_t* nal, size_t len, HevcSps& sps) {
    if (!nal || len < 4u) return false;
    RbspBitReader br;
    br.init_from_nal_payload(nal + 2, len - 2, std::min<size_t>(len - 2, 16384u));

    br.skip_bits(4);  // sps_video_parameter_set_id
    sps.max_sub_layers_minus1 = br.read_bits(3);
    if (!br.ok() || sps.max_sub_layers_minus1 > 6u) return false;
    br.skip_bits(1);  // sps_temporal_id_nesting_flag

    // profile_tier_level(1, sps_max_sub_layers_minus1)
    br.skip_bits(88);  // general profile/tier/compat/constraint
    br.skip_bits(8);   // general_level_idc
    uint8_t sub_p[8]{};
    uint8_t sub_l[8]{};
    for (uint32_t i = 0; i < sps.max_sub_layers_minus1; ++i) {
        sub_p[i] = static_cast<uint8_t>(br.read_bits(1));
        sub_l[i] = static_cast<uint8_t>(br.read_bits(1));
    }
    if (sps.max_sub_layers_minus1 > 0u) {
        for (uint32_t i = sps.max_sub_layers_minus1; i < 8u; ++i) {
            br.skip_bits(2);
        }
    }
    for (uint32_t i = 0; i < sps.max_sub_layers_minus1; ++i) {
        if (sub_p[i]) br.skip_bits(88);
        if (sub_l[i]) br.skip_bits(8);
    }

    sps.sps_id = br.read_ue();
    const uint32_t chroma_format_idc = br.read_ue();
    if (!br.ok() || chroma_format_idc > 3u) return false;
    sps.separate_colour_plane_flag = (chroma_format_idc == 3u) ? br.read_bits(1) : 0u;
    (void)br.read_ue();  // pic_width_in_luma_samples
    (void)br.read_ue();  // pic_height_in_luma_samples
    if (br.read_bits(1)) {  // conformance_window_flag
        (void)br.read_ue();
        (void)br.read_ue();
        (void)br.read_ue();
        (void)br.read_ue();
    }
    (void)br.read_ue();  // bit_depth_luma_minus8
    (void)br.read_ue();  // bit_depth_chroma_minus8
    sps.log2_max_pic_order_cnt_lsb = br.read_ue() + 4u;
    if (!br.ok() || sps.log2_max_pic_order_cnt_lsb < 4u || sps.log2_max_pic_order_cnt_lsb > 16u) {
        return false;
    }

    const uint32_t sub_layer_ordering = br.read_bits(1);
    for (uint32_t i = (sub_layer_ordering ? 0u : sps.max_sub_layers_minus1);
         i <= sps.max_sub_layers_minus1; ++i) {
        (void)br.read_ue();
        (void)br.read_ue();
        (void)br.read_ue();
    }
    for (int i = 0; i < 6; ++i) {
        (void)br.read_ue();  // log2_min/diff cb, tb, max_transform_hierarchy_depth
    }

    if (br.read_bits(1)) {  // scaling_list_enabled_flag
        if (br.read_bits(1)) {  // sps_scaling_list_data_present_flag
            for (int size_id = 0; size_id < 4; ++size_id) {
                const int step = (size_id == 3 && chroma_format_idc != 3u) ? 3 : 1;
                for (int mat_id = 0; mat_id < 6; mat_id += step) {
                    if (!br.read_bits(1)) {
                        (void)br.read_ue();
                    } else {
                        const int coef_num = std::min(64, 1 << (4 + (size_id << 1)));
                        if (size_id > 1) (void)br.read_se();
                        for (int k = 0; k < coef_num; ++k) (void)br.read_se();
                    }
                }
            }
        }
    }

    br.skip_bits(1);  // amp_enabled_flag
    br.skip_bits(1);  // sample_adaptive_offset_enabled_flag
    if (br.read_bits(1)) {  // pcm_enabled_flag
        br.skip_bits(8);
        (void)br.read_ue();
        (void)br.read_ue();
        br.skip_bits(1);
    }

    const uint32_t num_st_rps = br.read_ue();
    if (!br.ok() || num_st_rps > 64u) {
        return false;
    }
    sps.st_rps.resize(num_st_rps);
    for (uint32_t i = 0; i < num_st_rps; ++i) {
        if (!parse_hevc_st_rps(br, sps.st_rps, i, num_st_rps, sps.st_rps[i])) {
            return false;
        }
    }

    sps.long_term_ref_pics_present_flag = (br.read_bits(1) != 0u);
    sps.num_long_term_ref_pics_sps = 0u;
    if (sps.long_term_ref_pics_present_flag) {
        sps.num_long_term_ref_pics_sps = br.read_ue();
        if (!br.ok() || sps.num_long_term_ref_pics_sps > 32u) {
            return false;
        }
    }
    sps.valid = br.ok();
    return sps.valid;
}

inline bool parse_hevc_pps(const uint8_t* nal, size_t len, HevcPps& pps) {
    if (!nal || len < 3u) return false;
    RbspBitReader br;
    br.init_from_nal_payload(nal + 2, len - 2, 64u);
    pps.pps_id = br.read_ue();
    pps.sps_id = br.read_ue();
    pps.dependent_slice_segments_enabled_flag = (br.read_bits(1) != 0u);
    pps.output_flag_present_flag = (br.read_bits(1) != 0u);
    pps.num_extra_slice_header_bits = br.read_bits(3);
    pps.valid = br.ok();
    return pps.valid;
}

inline bool parse_hevc_format_description(CMFormatDescriptionRef fmt_desc, HevcParamSets& out) {
    out.sps.clear();
    out.pps.clear();
    out.raw_ps_nals.clear();
    if (!fmt_desc) return false;
    size_t ps_count = 0;
    int nal_len = 4;
    if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
            fmt_desc, 0, nullptr, nullptr, &ps_count, &nal_len) != noErr ||
        ps_count == 0) {
        return false;
    }
    out.raw_ps_nals.reserve(ps_count);
    for (size_t i = 0; i < ps_count; ++i) {
        const uint8_t* ps = nullptr;
        size_t pslen = 0;
        if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                fmt_desc, i, &ps, &pslen, nullptr, nullptr) != noErr ||
            !ps || pslen < 2u) {
            continue;
        }
        const uint8_t nt = (ps[0] >> 1) & 0x3Fu;
        if (nt == 32u || nt == 33u || nt == 34u) {
            out.raw_ps_nals.emplace_back(ps, ps + pslen);
        }
        if (nt == 33u) {
            HevcSps s{};
            if (parse_hevc_sps(ps, pslen, s)) {
                out.sps[s.sps_id] = std::move(s);
            }
        } else if (nt == 34u) {
            HevcPps p{};
            if (parse_hevc_pps(ps, pslen, p)) {
                out.pps[p.pps_id] = std::move(p);
            }
        }
    }
    return out.valid();
}

inline bool parse_hevc_sample_rps(const uint8_t* sample_data,
                                  size_t sample_len,
                                  int nal_length_size,
                                  const HevcParamSets& ps,
                                  HevcSampleRps& out) {
    out = HevcSampleRps{};
    if (!sample_data || sample_len <= static_cast<size_t>(nal_length_size) + 2u ||
        nal_length_size < 1 || nal_length_size > 4 || !ps.valid()) {
        return false;
    }

    size_t pos = 0;
    bool parsed_first_vcl = false;
    constexpr int kMaxNals = 256;

    for (int iter = 0;
         iter < kMaxNals && pos + static_cast<size_t>(nal_length_size) + 2u <= sample_len;
         ++iter) {
        const uint64_t nal_len = read_big_endian_uint(sample_data + pos, nal_length_size);
        if (nal_len < 2u ||
            pos + static_cast<size_t>(nal_length_size) + nal_len > sample_len) {
            return false;
        }
        const uint8_t* nal = sample_data + pos + static_cast<size_t>(nal_length_size);
        const uint8_t nt = (nal[0] >> 1) & 0x3Fu;
        const uint8_t tid_plus1 = nal[1] & 0x07u;
        if (tid_plus1 == 0u) {
            return false;
        }
        const uint8_t tid = static_cast<uint8_t>(tid_plus1 - 1u);

        if (nt == 32u || nt == 33u || nt == 34u) {
            out.has_inband_ps = true;
            if (!ps.matches_raw_ps(nal, static_cast<size_t>(nal_len))) {
                out.has_modified_inband_ps = true;
            }
        } else if (nt <= 31u && !parsed_first_vcl) {
            out.nal_type = nt;
            out.temporal_id = tid;
            out.is_idr = (nt == 19u || nt == 20u);
            out.is_bla = (nt == 16u || nt == 17u || nt == 18u);
            out.is_cra = (nt == 21u);
            out.is_leading = (nt == 6u || nt == 7u || nt == 8u || nt == 9u);
            out.is_sublayer_nonref =
                (nt == 0u || nt == 2u || nt == 4u || nt == 6u || nt == 8u ||
                 nt == 10u || nt == 12u || nt == 14u);

            RbspBitReader br;
            br.init_from_nal_payload(nal + 2, static_cast<size_t>(nal_len - 2u), 160u);
            const uint32_t first_slice = br.read_bits(1);
            if (!first_slice) {
                return false;
            }
            if (nt >= 16u && nt <= 23u) {
                br.skip_bits(1);  // no_output_of_prior_pics_flag
            }
            const uint32_t pps_id = br.read_ue();
            auto pit = ps.pps.find(pps_id);
            if (pit == ps.pps.end()) return false;
            const auto& pps = pit->second;

            auto sit = ps.sps.find(pps.sps_id);
            if (sit == ps.sps.end()) return false;
            const auto& sps = sit->second;
            out.log2_max_poc_lsb = sps.log2_max_pic_order_cnt_lsb;

            if (out.is_idr) {
                out.poc_lsb = 0;
                out.rps.delta_poc.clear();
                out.rps.used.clear();
                out.valid = br.ok();
            } else {
                if (pps.num_extra_slice_header_bits > 0u) {
                    br.skip_bits(static_cast<int>(pps.num_extra_slice_header_bits));
                }
                (void)br.read_ue();  // slice_type
                if (pps.output_flag_present_flag) {
                    br.skip_bits(1);
                }
                if (sps.separate_colour_plane_flag) {
                    br.skip_bits(2);
                }
                out.poc_lsb = static_cast<int32_t>(
                    br.read_bits(static_cast<int>(sps.log2_max_pic_order_cnt_lsb)));
                const uint32_t st_sps_flag = br.read_bits(1);
                if (!st_sps_flag) {
                    if (!parse_hevc_st_rps(
                            br, sps.st_rps, sps.st_rps.size(), sps.st_rps.size(), out.rps)) {
                        return false;
                    }
                } else {
                    if (sps.st_rps.empty()) {
                        return false;
                    }
                    uint32_t idx = 0u;
                    if (sps.st_rps.size() > 1u) {
                        int bits = 0;
                        size_t n = sps.st_rps.size() - 1u;
                        while (n > 0u) {
                            ++bits;
                            n >>= 1;
                        }
                        idx = br.read_bits(bits);
                    }
                    if (!br.ok() || idx >= sps.st_rps.size()) return false;
                    out.rps = sps.st_rps[idx];
                }
                if (sps.long_term_ref_pics_present_flag) {
                    uint32_t num_lt_sps = 0u;
                    if (sps.num_long_term_ref_pics_sps > 0u) {
                        num_lt_sps = br.read_ue();
                    }
                    const uint32_t num_lt_pics = br.read_ue();
                    if (!br.ok() || num_lt_sps > 0u || num_lt_pics > 0u) {
                        out.has_long_term = true;
                    }
                }
                out.valid = br.ok();
            }
            if (!out.valid) return false;
            parsed_first_vcl = true;
        }

        pos += static_cast<size_t>(nal_length_size) + static_cast<size_t>(nal_len);
    }

    return parsed_first_vcl && out.valid;
}

}  // namespace detail
}  // namespace metalcv
