#import <AVFoundation/AVFoundation.h>
#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>

#include "metalcv/decoder.hpp"

namespace metalcv {

void init_videotoolbox_once() {
    static std::once_flag s_vt_init_flag;
    std::call_once(s_vt_init_flag, []() {
        // Unlock Apple's supplemental VideoToolbox decoders (VP9 and AV1) on macOS.
        VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_VP9);
        VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_AV1);
    });
}

CodecSupport probe_codec_support() {
    init_videotoolbox_once();

    CodecSupport support;
    support.h264 = VTIsHardwareDecodeSupported(kCMVideoCodecType_H264) ? true : false;
    support.hevc = VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC) ? true : false;
    support.av1 = VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1) ? true : false;
    support.vp9 = VTIsHardwareDecodeSupported(kCMVideoCodecType_VP9) ? true : false;
    return support;
}

namespace detail {

namespace {

constexpr FourCharCode make_fourcc(char a, char b, char c, char d) noexcept {
    return (static_cast<FourCharCode>(static_cast<uint8_t>(a)) << 24) |
           (static_cast<FourCharCode>(static_cast<uint8_t>(b)) << 16) |
           (static_cast<FourCharCode>(static_cast<uint8_t>(c)) << 8) |
           static_cast<FourCharCode>(static_cast<uint8_t>(d));
}

std::string fourcc_to_string(FourCharCode code) {
    char buf[5];
    buf[0] = static_cast<char>((code >> 24) & 0xFF);
    buf[1] = static_cast<char>((code >> 16) & 0xFF);
    buf[2] = static_cast<char>((code >> 8) & 0xFF);
    buf[3] = static_cast<char>(code & 0xFF);
    buf[4] = '\0';
    for (int i = 0; i < 4; ++i) {
        if (buf[i] < 32 || buf[i] > 126) {
            return "unknown";
        }
    }
    return std::string(buf, 4);
}

bool cfstring_equals(CFTypeRef value, CFStringRef target) noexcept {
    if (!value || !target) return false;
    if (CFGetTypeID(value) != CFStringGetTypeID()) return false;
    return CFStringCompare(static_cast<CFStringRef>(value), target, 0) == kCFCompareEqualTo;
}

bool is_h264_fourcc(FourCharCode c) noexcept {
    return c == kCMVideoCodecType_H264 || c == make_fourcc('a', 'v', 'c', '3');
}

bool is_hevc_fourcc(FourCharCode c) noexcept {
    return c == kCMVideoCodecType_HEVC ||
           c == make_fourcc('h', 'e', 'v', '1') ||
           c == kCMVideoCodecType_DolbyVisionHEVC ||
           c == make_fourcc('d', 'v', 'h', 'e');
}

bool is_dolby_vision_fourcc(FourCharCode c) noexcept {
    return c == kCMVideoCodecType_DolbyVisionHEVC ||
           c == make_fourcc('d', 'v', 'h', 'e') ||
           c == make_fourcc('d', 'v', 'a', '1') ||
           c == make_fourcc('d', 'v', 'a', 'v') ||
           c == make_fourcc('d', 'a', 'v', '1');
}

}  // namespace

struct TrackFormatAnalysis {
    VideoInfo info;
    OSType preferred_pixel_format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    FourCharCode codec_fourcc = 0;
    bool is_dolby_vision_profile5 = false;
    bool is_full_range = false;
    bool is_h264 = false;
    bool is_hevc = false;
    int nal_length_size = 4;
    // Explicit container-level color signaling (e.g., from VP9 vpcC atom) used to override
    // VideoToolbox heuristic guesses ("ColorInfoGuessedBy"). Constants are immortal CFStringRefs.
    CFStringRef explicit_ycbcr_matrix = nullptr;
    CFStringRef explicit_color_primaries = nullptr;
    CFStringRef explicit_transfer_function = nullptr;
};

void patch_guessed_color_attachments(CVImageBufferRef pb,
                                     CFStringRef explicit_ycbcr_matrix,
                                     CFStringRef explicit_color_primaries,
                                     CFStringRef explicit_transfer_function) {
    if (!pb || (!explicit_ycbcr_matrix && !explicit_color_primaries && !explicit_transfer_function)) {
        return;
    }
    CFTypeRef guessed = CVBufferCopyAttachment(pb, CFSTR("ColorInfoGuessedBy"), nullptr);
    const bool was_guessed = (guessed != nullptr);
    if (guessed != nullptr) {
        CFRelease(guessed);
    }

    auto maybe_set = [&](CFStringRef key, CFStringRef value) {
        if (!value) return;
        if (was_guessed) {
            CVBufferSetAttachment(pb, key, value, kCVAttachmentMode_ShouldPropagate);
            return;
        }
        CFTypeRef existing = CVBufferCopyAttachment(pb, key, nullptr);
        if (existing == nullptr) {
            CVBufferSetAttachment(pb, key, value, kCVAttachmentMode_ShouldPropagate);
        } else {
            CFRelease(existing);
        }
    };

    maybe_set(kCVImageBufferYCbCrMatrixKey, explicit_ycbcr_matrix);
    maybe_set(kCVImageBufferColorPrimariesKey, explicit_color_primaries);
    maybe_set(kCVImageBufferTransferFunctionKey, explicit_transfer_function);
}

AVAssetTrack* load_first_video_track(AVAsset* asset, std::string& out_error) {
    if (!asset) {
        out_error = "Null AVAsset";
        return nil;
    }

    __block NSArray<AVAssetTrack*>* loaded_tracks = nil;
    __block NSError* load_error = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack*>* _Nullable tracks,
                                     NSError* _Nullable error) {
                     loaded_tracks = tracks;
                     load_error = error;
                     dispatch_semaphore_signal(sem);
                 }];

    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    if (load_error != nil) {
        out_error = std::string("Failed to load video tracks: ") +
                    (load_error.localizedDescription ? load_error.localizedDescription.UTF8String
                                                     : "unknown error");
        return nil;
    }
    if (!loaded_tracks || loaded_tracks.count == 0) {
        out_error = "No video track found in media file";
        return nil;
    }
    return loaded_tracks[0];
}

NSDictionary* make_pixel_buffer_attributes(OSType pixel_format) {
    return @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(pixel_format),
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
    };
}

CMTime map_sample_pts_to_track_time(AVAssetTrack* track, CMTime sample_pts) {
    if (!track || !CMTIME_IS_VALID(sample_pts)) {
        return sample_pts;
    }
    NSArray<AVAssetTrackSegment*>* segments = track.segments;
    if (!segments || segments.count == 0) {
        return sample_pts;
    }
    for (AVAssetTrackSegment* seg in segments) {
        if (seg.empty) continue;
        CMTimeRange src = seg.timeMapping.source;
        CMTimeRange dst = seg.timeMapping.target;
        if (CMTIMERANGE_IS_INVALID(src) || CMTIMERANGE_IS_INVALID(dst)) continue;
        if (CMTimeRangeContainsTime(src, sample_pts) ||
            CMTimeCompare(sample_pts, src.start) == 0) {
            CMTime mapped = CMTimeMapTimeFromRangeToRange(sample_pts, src, dst);
            if (CMTIME_IS_VALID(mapped)) {
                return mapped;
            }
        }
    }
    // Fallback: use first non-empty segment offset if sample_pts is at boundary.
    for (AVAssetTrackSegment* seg in segments) {
        if (seg.empty) continue;
        CMTimeRange src = seg.timeMapping.source;
        CMTimeRange dst = seg.timeMapping.target;
        if (CMTIMERANGE_IS_VALID(src) && CMTIMERANGE_IS_VALID(dst) &&
            CMTimeCompare(src.duration, kCMTimeZero) > 0 &&
            CMTimeCompare(dst.duration, kCMTimeZero) > 0) {
            CMTime mapped = CMTimeMapTimeFromRangeToRange(sample_pts, src, dst);
            if (CMTIME_IS_VALID(mapped)) {
                return mapped;
            }
        }
    }
    return sample_pts;
}

TrackFormatAnalysis analyze_video_track(AVAsset* asset,
                                        AVAssetTrack* track,
                                        int64_t exact_frame_count_override) {
    init_videotoolbox_once();

    TrackFormatAnalysis out;
    if (!track) {
        return out;
    }

    NSArray* format_descs = track.formatDescriptions;
    CMFormatDescriptionRef fmt_desc = nullptr;
    if (format_descs && format_descs.count > 0) {
        fmt_desc = (__bridge CMFormatDescriptionRef)format_descs[0];
    }

    bool is_10bit = false;
    bool saw_explicit_bpc = false;
    bool saw_explicit_codec_bitdepth = false;
    bool is_hdr_transfer = false;
    bool is_dv = false;
    bool has_standard_primaries = false;
    bool has_standard_transfer = false;
    bool found_dv_profile = false;
    int dv_profile = -1;

    if (fmt_desc != nullptr) {
        FourCharCode sub_type = CMFormatDescriptionGetMediaSubType(fmt_desc);
        out.codec_fourcc = sub_type;
        out.is_h264 = is_h264_fourcc(sub_type);
        out.is_hevc = is_hevc_fourcc(sub_type);

        // Codec name & hardware decode probing.
        if (out.is_h264) {
            out.info.codec = "h264";
            out.info.has_hardware_decode =
                VTIsHardwareDecodeSupported(kCMVideoCodecType_H264) ? true : false;
        } else if (sub_type == kCMVideoCodecType_HEVC ||
                   sub_type == make_fourcc('h', 'e', 'v', '1')) {
            out.info.codec = "hevc";
            out.info.has_hardware_decode =
                VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC) ? true : false;
        } else if (sub_type == kCMVideoCodecType_DolbyVisionHEVC ||
                   sub_type == make_fourcc('d', 'v', 'h', 'e')) {
            out.info.codec = "hevc";
            out.info.has_hardware_decode =
                VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC) ? true : false;
        } else if (sub_type == kCMVideoCodecType_AV1) {
            out.info.codec = "av1";
            out.info.has_hardware_decode =
                VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1) ? true : false;
        } else if (sub_type == kCMVideoCodecType_VP9) {
            out.info.codec = "vp9";
            out.info.has_hardware_decode =
                VTIsHardwareDecodeSupported(kCMVideoCodecType_VP9) ? true : false;
        } else {
            out.info.codec = fourcc_to_string(sub_type);
            out.info.has_hardware_decode =
                VTIsHardwareDecodeSupported(sub_type) ? true : false;
        }

        // Dimensions: prefer Clean Aperture so cropped/odd-resolution frames match CVImageBufferGetCleanRect.
        CGRect clean_rect = CMVideoFormatDescriptionGetCleanAperture(fmt_desc, true);
        if (clean_rect.size.width > 0.0 && clean_rect.size.height > 0.0) {
            out.info.width = static_cast<int32_t>(std::lround(clean_rect.size.width));
            out.info.height = static_cast<int32_t>(std::lround(clean_rect.size.height));
        } else {
            CMVideoDimensions dims = CMVideoFormatDescriptionGetDimensions(fmt_desc);
            out.info.width = dims.width;
            out.info.height = dims.height;
        }

        // Extract NAL length prefix size for H.264 / HEVC (typically 4 bytes in MP4).
        if (out.is_h264) {
            int nal_len = 4;
            if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                    fmt_desc, 0, nullptr, nullptr, nullptr, &nal_len) == noErr &&
                nal_len >= 1 && nal_len <= 4) {
                out.nal_length_size = nal_len;
            }
        } else if (out.is_hevc) {
            int nal_len = 4;
            if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                    fmt_desc, 0, nullptr, nullptr, nullptr, &nal_len) == noErr &&
                nal_len >= 1 && nal_len <= 4) {
                out.nal_length_size = nal_len;
            }
        }

        // Inspect format description extensions for bit depth, range, transfer, primaries, and Dolby Vision.
        CFDictionaryRef exts = CMFormatDescriptionGetExtensions(fmt_desc);
        if (exts != nullptr) {
            CFTypeRef full_range_val =
                CFDictionaryGetValue(exts, kCMFormatDescriptionExtension_FullRangeVideo);
            if (full_range_val && CFGetTypeID(full_range_val) == CFBooleanGetTypeID()) {
                out.is_full_range = CFBooleanGetValue(static_cast<CFBooleanRef>(full_range_val));
            }

            CFTypeRef bpc_val =
                CFDictionaryGetValue(exts, kCMFormatDescriptionExtension_BitsPerComponent);
            if (bpc_val && CFGetTypeID(bpc_val) == CFNumberGetTypeID()) {
                int bpc = 8;
                if (CFNumberGetValue(static_cast<CFNumberRef>(bpc_val), kCFNumberIntType, &bpc)) {
                    saw_explicit_bpc = true;
                    if (bpc >= 10) {
                        is_10bit = true;
                    }
                }
            }

            CFTypeRef transfer_val =
                CFDictionaryGetValue(exts, kCMFormatDescriptionExtension_TransferFunction);
            if (transfer_val) {
                if (cfstring_equals(transfer_val,
                                    kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG) ||
                    cfstring_equals(transfer_val,
                                    kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ)) {
                    is_hdr_transfer = true;
                    has_standard_transfer = true;
                } else if (cfstring_equals(transfer_val,
                                           kCMFormatDescriptionTransferFunction_ITU_R_709_2) ||
                           cfstring_equals(transfer_val,
                                           kCMFormatDescriptionTransferFunction_ITU_R_2020) ||
                           cfstring_equals(transfer_val,
                                           kCMFormatDescriptionTransferFunction_sRGB)) {
                    has_standard_transfer = true;
                }
            }

            CFTypeRef primaries_val =
                CFDictionaryGetValue(exts, kCMFormatDescriptionExtension_ColorPrimaries);
            if (primaries_val) {
                if (cfstring_equals(primaries_val,
                                    kCMFormatDescriptionColorPrimaries_ITU_R_2020) ||
                    cfstring_equals(primaries_val,
                                    kCMFormatDescriptionColorPrimaries_ITU_R_709_2) ||
                    cfstring_equals(primaries_val,
                                    kCMFormatDescriptionColorPrimaries_P3_D65) ||
                    cfstring_equals(primaries_val,
                                    kCMFormatDescriptionColorPrimaries_SMPTE_C) ||
                    cfstring_equals(primaries_val,
                                    kCMFormatDescriptionColorPrimaries_EBU_3213)) {
                    has_standard_primaries = true;
                }
            }

            // Inspect codec configuration atoms (hvcC, av1C, vpcC, dvcC, dvvC).
            CFTypeRef atoms_val = CFDictionaryGetValue(
                exts, kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms);
            if (atoms_val && CFGetTypeID(atoms_val) == CFDictionaryGetTypeID()) {
                NSDictionary* atoms = (__bridge NSDictionary*)atoms_val;

                // HEVC hvcC box (ISO/IEC 14496-15)
                NSData* hvcc = atoms[@"hvcC"];
                if ([hvcc isKindOfClass:[NSData class]] && hvcc.length >= 18) {
                    const uint8_t* b = static_cast<const uint8_t*>(hvcc.bytes);
                    uint8_t profile_idc = b[1] & 0x1F;
                    uint8_t bit_depth_luma = static_cast<uint8_t>((b[17] & 0x07) + 8);
                    saw_explicit_codec_bitdepth = true;
                    if (bit_depth_luma >= 10 || profile_idc == 2) {
                        is_10bit = true;
                    }
                }

                // AV1 av1C box
                NSData* av1c = atoms[@"av1C"];
                if ([av1c isKindOfClass:[NSData class]] && av1c.length >= 3) {
                    const uint8_t* b = static_cast<const uint8_t*>(av1c.bytes);
                    // byte 2 bit 6: high_bitdepth
                    saw_explicit_codec_bitdepth = true;
                    if ((b[2] & 0x40) != 0) {
                        is_10bit = true;
                    }
                }

                // VP9 vpcC box (FullBox: 4-byte version/flags + profile + level + bitDepth/range
                // + colourPrimaries + transferCharacteristics + matrixCoefficients)
                NSData* vpcc = atoms[@"vpcC"];
                if ([vpcc isKindOfClass:[NSData class]] && vpcc.length >= 7) {
                    const uint8_t* b = static_cast<const uint8_t*>(vpcc.bytes);
                    uint8_t profile = b[4];
                    uint8_t bit_depth = static_cast<uint8_t>((b[6] >> 4) & 0x0F);
                    if ((b[6] & 0x01u) != 0u) {
                        out.is_full_range = true;
                    }
                    saw_explicit_codec_bitdepth = true;
                    if (profile == 2 || bit_depth >= 10) {
                        is_10bit = true;
                    }
                    if (vpcc.length >= 10) {
                        const uint8_t cp = b[7];
                        const uint8_t tc = b[8];
                        const uint8_t mc = b[9];
                        if (cp == 1) {
                            out.explicit_color_primaries = kCVImageBufferColorPrimaries_ITU_R_709_2;
                        } else if (cp == 5) {
                            out.explicit_color_primaries = kCVImageBufferColorPrimaries_EBU_3213;
                        } else if (cp == 6) {
                            out.explicit_color_primaries = kCVImageBufferColorPrimaries_SMPTE_C;
                        } else if (cp == 9) {
                            out.explicit_color_primaries = kCVImageBufferColorPrimaries_ITU_R_2020;
                        } else if (cp == 12) {
                            out.explicit_color_primaries = kCVImageBufferColorPrimaries_P3_D65;
                        }

                        if (tc == 1 || tc == 6 || tc == 14 || tc == 15) {
                            out.explicit_transfer_function = kCVImageBufferTransferFunction_ITU_R_709_2;
                        } else if (tc == 13) {
                            out.explicit_transfer_function = kCVImageBufferTransferFunction_sRGB;
                        } else if (tc == 16) {
                            out.explicit_transfer_function =
                                kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ;
                            is_hdr_transfer = true;
                        } else if (tc == 18) {
                            out.explicit_transfer_function =
                                kCVImageBufferTransferFunction_ITU_R_2100_HLG;
                            is_hdr_transfer = true;
                        }

                        if (mc == 1) {
                            out.explicit_ycbcr_matrix = kCVImageBufferYCbCrMatrix_ITU_R_709_2;
                        } else if (mc == 5 || mc == 6) {
                            out.explicit_ycbcr_matrix = kCVImageBufferYCbCrMatrix_ITU_R_601_4;
                        } else if (mc == 7) {
                            out.explicit_ycbcr_matrix = kCVImageBufferYCbCrMatrix_SMPTE_240M_1995;
                        } else if (mc == 9 || mc == 10) {
                            out.explicit_ycbcr_matrix = kCVImageBufferYCbCrMatrix_ITU_R_2020;
                        }
                    }
                }

                // Dolby Vision dvcC / dvvC box
                NSData* dvc = atoms[@"dvcC"];
                if (![dvc isKindOfClass:[NSData class]]) {
                    dvc = atoms[@"dvvC"];
                }
                if ([dvc isKindOfClass:[NSData class]] && dvc.length >= 5) {
                    const uint8_t* b = static_cast<const uint8_t*>(dvc.bytes);
                    dv_profile = static_cast<int>((b[2] >> 1) & 0x7F);
                    found_dv_profile = true;
                    saw_explicit_codec_bitdepth = true;
                    is_10bit = true;
                }
            }
        }

        // Dolby Vision Profile 5 detection:
        // - Explicit dvcC/dvvC with dv_profile == 5, OR
        // - Dolby Vision FourCC (dvh1/dvhe/...) lacking standard primaries/transfer (IPT-PQ-C2).
        // Standard iPhone Dolby Vision Profile 8.4 (dv_profile == 8 with BT.2020 + HLG) stays P010!
        if (found_dv_profile) {
            if (dv_profile == 5) {
                out.is_dolby_vision_profile5 = true;
            }
        } else if (is_dolby_vision_fourcc(sub_type)) {
            if (!has_standard_primaries || !has_standard_transfer) {
                out.is_dolby_vision_profile5 = true;
            }
            is_10bit = true;
        }
    }

    // Fallback dimensions from AVAssetTrack.naturalSize if format description gave 0.
    if (out.info.width <= 0 || out.info.height <= 0) {
        CGSize nat = track.naturalSize;
        out.info.width = static_cast<int32_t>(std::lround(std::fabs(nat.width)));
        out.info.height = static_cast<int32_t>(std::lround(std::fabs(nat.height)));
    }

    // Extract clockwise display rotation (0, 90, 180, 270) from track preferredTransform (tkhd matrix).
    {
        CGAffineTransform t = track.preferredTransform;
        int32_t rot_deg = 0;
        const double scale_a = std::hypot(static_cast<double>(t.a), static_cast<double>(t.b));
        if (scale_a > 1e-6) {
            const double angle =
                std::atan2(static_cast<double>(t.b), static_cast<double>(t.a)) * (180.0 / M_PI);
            const int32_t snapped = static_cast<int32_t>(std::llround(angle / 90.0)) * 90;
            rot_deg = ((snapped % 360) + 360) % 360;
        }
        out.info.rotation = rot_deg;
        if (rot_deg == 90 || rot_deg == 270) {
            std::swap(out.info.width, out.info.height);
        }
    }

    is_dv = out.is_dolby_vision_profile5 || found_dv_profile || is_dolby_vision_fourcc(out.codec_fourcc);
    if (is_hdr_transfer && !saw_explicit_bpc && !saw_explicit_codec_bitdepth) {
        is_10bit = true;
    }

    out.info.is_10bit = is_10bit;
    out.info.is_hdr = is_hdr_transfer || is_dv;
    out.info.is_hdr_10bit = out.info.is_10bit && out.info.is_hdr;

    // Pixel format policy:
    // - Dolby Vision Profile 5 -> 32BGRA so Apple's pipeline handles proprietary IPT-PQ-C2 reshaping.
    // - 10-bit (SDR or HDR: HEVC Main10, AV1 10-bit, VP9 Profile 2, DV 8.4) -> P010 (x420 / xf20).
    // - Standard 8-bit SDR -> NV12 (420v / 420f).
    if (out.is_dolby_vision_profile5) {
        out.preferred_pixel_format = kCVPixelFormatType_32BGRA;
    } else if (out.info.is_10bit || out.info.is_hdr) {
        out.preferred_pixel_format = out.is_full_range
                                         ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                                         : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
    } else {
        out.preferred_pixel_format = out.is_full_range
                                         ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                                         : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    }

    // Duration.
    CMTime dur = track.timeRange.duration;
    if (!CMTIME_IS_NUMERIC(dur) || CMTimeCompare(dur, kCMTimeZero) <= 0) {
        dur = asset ? asset.duration : kCMTimeZero;
    }
    if (CMTIME_IS_NUMERIC(dur) && CMTimeCompare(dur, kCMTimeZero) > 0) {
        out.info.duration_sec = CMTimeGetSeconds(dur);
    }

    // Exact frame count via override or fast AVSampleCursor jump.
    if (exact_frame_count_override >= 0) {
        out.info.frame_count = exact_frame_count_override;
    } else {
        @autoreleasepool {
            AVSampleCursor* cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
            if (cursor != nil) {
                int64_t stepped = [cursor stepInDecodeOrderByCount:1000000000LL];
                out.info.frame_count = stepped + 1;
            }
        }
    }

    // Nominal FPS (handle VFR or missing nominalFrameRate gracefully).
    double fps = static_cast<double>(track.nominalFrameRate);
    if (fps <= 0.0) {
        CMTime min_dur = track.minFrameDuration;
        if (CMTIME_IS_NUMERIC(min_dur) && CMTimeCompare(min_dur, kCMTimeZero) > 0) {
            fps = 1.0 / CMTimeGetSeconds(min_dur);
        }
    }
    if (fps <= 0.0 && out.info.frame_count > 0 && out.info.duration_sec > 0.0) {
        fps = static_cast<double>(out.info.frame_count) / out.info.duration_sec;
    }
    out.info.fps = fps;

    if (out.info.frame_count <= 0 && out.info.duration_sec > 0.0 && out.info.fps > 0.0) {
        out.info.frame_count = static_cast<int64_t>(std::llround(out.info.duration_sec * out.info.fps));
    }

    return out;
}

}  // namespace detail
}  // namespace metalcv
