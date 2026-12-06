#include <metal_stdlib>
using namespace metal;

// -----------------------------------------------------------------------------
// Compile-time specialization constants (eliminates runtime branches & dead HDR
// math in SDR pipelines, reducing register pressure and increasing occupancy).
// -----------------------------------------------------------------------------
constant bool kHasTransfer   [[function_constant(0)]];
constant bool kLayoutNCHW    [[function_constant(1)]];
constant uint kPixelFormat   [[function_constant(2)]];  // 0 = RGB, 1 = BGR, 2 = RGBA
constant bool kNormalize     [[function_constant(3)]];
constant uint kAATapsX       [[function_constant(4)]];  // 1..8 (compile-time unrolled!)
constant uint kAATapsY       [[function_constant(5)]];  // 1..8
constant uint kCAATapsX      [[function_constant(6)]];  // 1..5
constant uint kCAATapsY      [[function_constant(7)]];  // 1..5
constant uint kRotation      [[function_constant(8)]];  // 0 = 0°, 1 = 90° CW, 2 = 180°, 3 = 270° CW

// -----------------------------------------------------------------------------
// Uniforms shared between Objective-C++ (metal_processor.mm) and MSL.
// Explicit 16-byte aligned layout (total 256 bytes, no float3 padding pitfalls).
// -----------------------------------------------------------------------------
struct PreprocessUniforms {
    ulong dst_elem_offset;      // Element offset into contiguous output buffer (0..N)

    uint dst_width;
    uint dst_height;
    uint aa_taps_x;             // Luma/BGRA taps in X (1..8)
    uint aa_taps_y;             // Luma/BGRA taps in Y (1..8)

    uint pixel_format;          // 0 = RGB, 1 = BGR, 2 = RGBA
    uint layout;                // 0 = HWC, 1 = NCHW
    uint transfer_mode;         // 0 = NONE, 1 = HLG_TO_SRGB, 2 = PQ_TO_SRGB, 3 = SDR_GAMUT_TO_SRGB
    uint normalize_enabled;     // 0 = off, 1 = (val - mean) * inv_std

    uint c_aa_taps_x;           // Chroma (UV) taps in X (1..5, half-res aware)
    uint c_aa_taps_y;           // Chroma (UV) taps in Y (1..5, half-res aware)

    // Clean aperture UV rect for luma (or BGRA): xy = origin, zw = scale
    float4 y_uv_rect;
    // Clean aperture UV clamp bounds for luma (or BGRA): xy = min, zw = max
    float4 y_uv_clamp;
    // Clean aperture UV rect for chroma (UV plane): xy = origin, zw = scale
    float4 c_uv_rect;
    // Clean aperture UV clamp bounds for chroma (UV plane): xy = min, zw = max
    float4 c_uv_clamp;

    // Precomputed reciprocals: xy = (1/dst_w, 1/dst_h), zw = (1/(aa_x*aa_y), 1/(c_aa_x*c_aa_y))
    float4 inv_params;

    // Pre-folded YCbCr -> R'G'B' affine transform (range unpacking folded on CPU):
    //   R' = dot(ycbcr_row0.xyz, float3(y_raw, u_raw, v_raw)) + ycbcr_row0.w
    float4 ycbcr_row0;
    float4 ycbcr_row1;
    float4 ycbcr_row2;

    // Linear gamut conversion 3x3 matrix (e.g. BT.2020->BT.709 or P3->BT.709), rows in .xyz
    float4 gamut_row0;
    float4 gamut_row1;
    float4 gamut_row2;

    // Normalization parameters in RGB channel order (R, G, B); BGR swizzle occurs after normalization.
    float4 norm_mean;
    float4 norm_inv_std;
};

constexpr sampler kLinearSampler(
    coord::normalized,
    address::clamp_to_edge,
    filter::linear
);

// -----------------------------------------------------------------------------
// Color transfer & tone-mapping helpers
// -----------------------------------------------------------------------------

// ITU-R BT.2100 HLG Inverse OETF: E' in [0, 1] -> scene-referred linear E in [0, 1]
inline float hlg_oetf_inv(float ep) {
    constexpr float a = 0.17883277f;
    constexpr float b = 0.28466892f;  // 1.0 - 4.0 * a
    constexpr float c = 0.55991073f;  // 0.5 - a * ln(4.0 * a)
    ep = clamp(ep, 0.0f, 1.0f);
    if (ep <= 0.5f) {
        return (ep * ep) * (1.0f / 3.0f);
    }
    return (exp((ep - c) / a) + b) * (1.0f / 12.0f);
}

// SMPTE ST 2084 (PQ) Inverse EOTF: E' in [0, 1] -> display linear [0, 1] (1.0 = 10,000 nits)
inline float pq_eotf_inv(float ep) {
    constexpr float m1 = 0.1593017578125f;   // 2610.0 / 16384.0
    constexpr float m2 = 78.84375f;          // 2523.0 / 32.0
    constexpr float c1 = 0.8359375f;         // 3424.0 / 4096.0
    constexpr float c2 = 18.8515625f;        // 2413.0 / 128.0
    constexpr float c3 = 18.6875f;           // 2392.0 / 128.0
    ep = clamp(ep, 0.0f, 1.0f);
    float p = pow(ep, 1.0f / m2);
    float num = max(p - c1, 0.0f);
    float den = max(c2 - c3 * p, 1e-6f);
    return pow(num / den, 1.0f / m1);
}

inline float srgb_to_linear(float v) {
    v = clamp(v, 0.0f, 1.0f);
    return (v <= 0.04045f) ? (v / 12.92f) : pow((v + 0.055f) / 1.055f, 2.4f);
}

inline float linear_to_srgb(float v) {
    v = clamp(v, 0.0f, 1.0f);
    return (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
}

inline float3 tonemap_hdr_to_sdr(float3 rgb_sdr) {
    constexpr float3 kLuma2020 = float3(0.2627f, 0.6780f, 0.0593f);
    constexpr float kKnee = 0.80f;
    float L = dot(rgb_sdr, kLuma2020);
    if (L <= kKnee || L <= 1e-6f) {
        return rgb_sdr;
    }
    float x = (L - kKnee) / (1.0f - kKnee);
    float L_out = kKnee + (1.0f - kKnee) * (x / (1.0f + x));
    return rgb_sdr * (L_out / L);
}

inline float3 apply_gamut_matrix(float3 rgb_lin, constant PreprocessUniforms& u) {
    return float3(
        dot(u.gamut_row0.xyz, rgb_lin),
        dot(u.gamut_row1.xyz, rgb_lin),
        dot(u.gamut_row2.xyz, rgb_lin)
    );
}

inline float3 process_color_space(float3 rgb_prime, constant PreprocessUniforms& u) {
    if (!kHasTransfer) {
        return saturate(rgb_prime);
    }

    float3 rgb_lin;
    if (u.transfer_mode == 1u) {
        float3 scene_lin = float3(
            hlg_oetf_inv(rgb_prime.r),
            hlg_oetf_inv(rgb_prime.g),
            hlg_oetf_inv(rgb_prime.b)
        );
        constexpr float3 kLuma2020 = float3(0.2627f, 0.6780f, 0.0593f);
        float Y_s = dot(scene_lin, kLuma2020);
        float ootf_gain = (Y_s > 1e-6f) ? pow(Y_s, 0.2f) : 0.0f;
        float3 rgb_sdr = (scene_lin * ootf_gain) * (1.0f / 0.203f);
        rgb_lin = tonemap_hdr_to_sdr(rgb_sdr);
    } else if (u.transfer_mode == 2u) {
        float3 disp_10k = float3(
            pq_eotf_inv(rgb_prime.r),
            pq_eotf_inv(rgb_prime.g),
            pq_eotf_inv(rgb_prime.b)
        );
        float3 rgb_sdr = disp_10k * (10000.0f / 203.0f);
        rgb_lin = tonemap_hdr_to_sdr(rgb_sdr);
    } else {
        rgb_lin = float3(
            srgb_to_linear(rgb_prime.r),
            srgb_to_linear(rgb_prime.g),
            srgb_to_linear(rgb_prime.b)
        );
    }

    float3 rgb_709 = apply_gamut_matrix(rgb_lin, u);
    return float3(
        linear_to_srgb(rgb_709.r),
        linear_to_srgb(rgb_709.g),
        linear_to_srgb(rgb_709.b)
    );
}

// -----------------------------------------------------------------------------
// Adaptive hardware bilinear sampling helpers (YCbCr bi-planar & BGRA)
// -----------------------------------------------------------------------------

inline float3 yuv_to_rgb(float y_raw, float2 uv_raw, constant PreprocessUniforms& u) {
    float3 yuv = float3(y_raw, uv_raw.x, uv_raw.y);
    float3 rgb_prime = float3(
        dot(u.ycbcr_row0.xyz, yuv) + u.ycbcr_row0.w,
        dot(u.ycbcr_row1.xyz, yuv) + u.ycbcr_row1.w,
        dot(u.ycbcr_row2.xyz, yuv) + u.ycbcr_row2.w
    );
    return process_color_space(rgb_prime, u);
}

inline void rotated_src_cell(
    uint2 gid,
    float2 inv_dst,
    thread float2& cell_origin,
    thread float2& cell_size
) {
    if (kRotation == 0u) {
        cell_origin = float2(gid) * inv_dst;
        cell_size = inv_dst;
    } else if (kRotation == 1u) {
        // 90 deg CW: source (sx, sy) = (ty, 1 - tx)
        cell_origin = float2(float(gid.y) * inv_dst.y, 1.0f - float(gid.x + 1u) * inv_dst.x);
        cell_size = float2(inv_dst.y, inv_dst.x);
    } else if (kRotation == 2u) {
        // 180 deg: source (sx, sy) = (1 - tx, 1 - ty)
        cell_origin = float2(
            1.0f - float(gid.x + 1u) * inv_dst.x,
            1.0f - float(gid.y + 1u) * inv_dst.y
        );
        cell_size = inv_dst;
    } else {
        // 270 deg CW (90 deg CCW): source (sx, sy) = (1 - ty, tx)
        cell_origin = float2(1.0f - float(gid.y + 1u) * inv_dst.y, float(gid.x) * inv_dst.x);
        cell_size = float2(inv_dst.y, inv_dst.x);
    }
}

inline float3 sample_yuv_pixel(
    texture2d<float, access::sample> y_tex,
    texture2d<float, access::sample> uv_tex,
    uint2 gid,
    constant PreprocessUniforms& u
) {
    float2 inv_dst = u.inv_params.xy;
    float2 cell_origin, cell_size;
    rotated_src_cell(gid, inv_dst, cell_origin, cell_size);
    float y_raw = 0.0f;
    float2 uv_raw = float2(0.0f);

    if (kAATapsX <= 1u && kAATapsY <= 1u) {
        // Fast 1x1 bilinear
        float2 t = fma(0.5f, cell_size, cell_origin);
        float2 uv_y = clamp(fma(t, u.y_uv_rect.zw, u.y_uv_rect.xy), u.y_uv_clamp.xy, u.y_uv_clamp.zw);
        float2 uv_c = clamp(fma(t, u.c_uv_rect.zw, u.c_uv_rect.xy), u.c_uv_clamp.xy, u.c_uv_clamp.zw);
        y_raw = y_tex.sample(kLinearSampler, uv_y).r;
        uv_raw = uv_tex.sample(kLinearSampler, uv_c).rg;
    } else {
        // Compile-time unrolled N x M luma grid + half-res-aware chroma grid.
        // Precomputing vx[] / cx[] once in registers avoids redundant FMA+clamp inside iy loop.
        float2 y_pix_step = u.y_uv_rect.zw * cell_size;
        float2 y_tap_step = y_pix_step / float2(float(kAATapsX), float(kAATapsY));
        float2 y_base = fma(cell_origin, u.y_uv_rect.zw, u.y_uv_rect.xy) + 0.5f * y_tap_step;

        float vx[8];
        #pragma unroll
        for (uint ix = 0u; ix < kAATapsX; ++ix) {
            vx[ix] = clamp(fma(float(ix), y_tap_step.x, y_base.x), u.y_uv_clamp.x, u.y_uv_clamp.z);
        }
        #pragma unroll
        for (uint iy = 0u; iy < kAATapsY; ++iy) {
            float vy = clamp(fma(float(iy), y_tap_step.y, y_base.y), u.y_uv_clamp.y, u.y_uv_clamp.w);
            #pragma unroll
            for (uint ix = 0u; ix < kAATapsX; ++ix) {
                y_raw += y_tex.sample(kLinearSampler, float2(vx[ix], vy)).r;
            }
        }
        y_raw *= (1.0f / float(kAATapsX * kAATapsY));

        if (kCAATapsX <= 1u && kCAATapsY <= 1u) {
            float2 t = fma(0.5f, cell_size, cell_origin);
            float2 uv_c = clamp(fma(t, u.c_uv_rect.zw, u.c_uv_rect.xy), u.c_uv_clamp.xy, u.c_uv_clamp.zw);
            uv_raw = uv_tex.sample(kLinearSampler, uv_c).rg;
        } else {
            float2 c_pix_step = u.c_uv_rect.zw * cell_size;
            float2 c_tap_step = c_pix_step / float2(float(kCAATapsX), float(kCAATapsY));
            float2 c_base = fma(cell_origin, u.c_uv_rect.zw, u.c_uv_rect.xy) + 0.5f * c_tap_step;

            float cx[5];
            #pragma unroll
            for (uint ix = 0u; ix < kCAATapsX; ++ix) {
                cx[ix] = clamp(fma(float(ix), c_tap_step.x, c_base.x), u.c_uv_clamp.x, u.c_uv_clamp.z);
            }
            #pragma unroll
            for (uint iy = 0u; iy < kCAATapsY; ++iy) {
                float vy = clamp(fma(float(iy), c_tap_step.y, c_base.y), u.c_uv_clamp.y, u.c_uv_clamp.w);
                #pragma unroll
                for (uint ix = 0u; ix < kCAATapsX; ++ix) {
                    uv_raw += uv_tex.sample(kLinearSampler, float2(cx[ix], vy)).rg;
                }
            }
            uv_raw *= (1.0f / float(kCAATapsX * kCAATapsY));
        }
    }

    return yuv_to_rgb(y_raw, uv_raw, u);
}

inline float4 sample_bgra_pixel(
    texture2d<float, access::sample> bgra_tex,
    uint2 gid,
    constant PreprocessUniforms& u
) {
    float2 inv_dst = u.inv_params.xy;
    float2 cell_origin, cell_size;
    rotated_src_cell(gid, inv_dst, cell_origin, cell_size);
    float4 rgba = float4(0.0f);

    if (kAATapsX <= 1u && kAATapsY <= 1u) {
        float2 t = fma(0.5f, cell_size, cell_origin);
        float2 uv = clamp(fma(t, u.y_uv_rect.zw, u.y_uv_rect.xy), u.y_uv_clamp.xy, u.y_uv_clamp.zw);
        rgba = bgra_tex.sample(kLinearSampler, uv);
    } else {
        float2 pix_step = u.y_uv_rect.zw * cell_size;
        float2 tap_step = pix_step / float2(float(kAATapsX), float(kAATapsY));
        float2 base = fma(cell_origin, u.y_uv_rect.zw, u.y_uv_rect.xy) + 0.5f * tap_step;

        float vx[8];
        #pragma unroll
        for (uint ix = 0u; ix < kAATapsX; ++ix) {
            vx[ix] = clamp(fma(float(ix), tap_step.x, base.x), u.y_uv_clamp.x, u.y_uv_clamp.z);
        }
        #pragma unroll
        for (uint iy = 0u; iy < kAATapsY; ++iy) {
            float vy = clamp(fma(float(iy), tap_step.y, base.y), u.y_uv_clamp.y, u.y_uv_clamp.w);
            #pragma unroll
            for (uint ix = 0u; ix < kAATapsX; ++ix) {
                rgba += bgra_tex.sample(kLinearSampler, float2(vx[ix], vy));
            }
        }
        rgba *= (1.0f / float(kAATapsX * kAATapsY));
    }

    float3 rgb = process_color_space(rgba.rgb, u);
    return float4(rgb, saturate(rgba.a));
}

// -----------------------------------------------------------------------------
// Channel swizzle, normalization, and scalar/vectorized output writers
// -----------------------------------------------------------------------------

inline float4 format_and_normalize(float3 rgb, float alpha, constant PreprocessUniforms& u) {
    float3 c = rgb;
    if (kNormalize) {
        c = (c - u.norm_mean.xyz) * u.norm_inv_std.xyz;
    }
    if (kPixelFormat == 1u) {
        c = c.bgr;
    }
    return float4(c, alpha);
}

inline uchar float_to_u8(float v) {
    return uchar(clamp(floor(v * 255.0f + 0.5f), 0.0f, 255.0f));
}

template <typename T>
inline void write_output_pixel(
    device T* out,
    uint2 gid,
    T c0,
    T c1,
    T c2,
    T c3,
    constant PreprocessUniforms& u
) {
    ulong pix = ulong(gid.y) * ulong(u.dst_width) + ulong(gid.x);

    if (!kLayoutNCHW) {
        if (kPixelFormat == 2u) {
            ulong base = u.dst_elem_offset + pix * 4ul;
            out[base + 0ul] = c0;
            out[base + 1ul] = c1;
            out[base + 2ul] = c2;
            out[base + 3ul] = c3;
        } else {
            ulong base = u.dst_elem_offset + pix * 3ul;
            out[base + 0ul] = c0;
            out[base + 1ul] = c1;
            out[base + 2ul] = c2;
        }
    } else {
        ulong plane_stride = ulong(u.dst_width) * ulong(u.dst_height);
        ulong base = u.dst_elem_offset + pix;
        out[base + 0ul * plane_stride] = c0;
        out[base + 1ul * plane_stride] = c1;
        out[base + 2ul * plane_stride] = c2;
        if (kPixelFormat == 2u) {
            out[base + 3ul * plane_stride] = c3;
        }
    }
}

// -----------------------------------------------------------------------------
// Standard 1-pixel-per-thread Compute Kernel Entry Points (6 typed entry points)
// -----------------------------------------------------------------------------

kernel void fused_preprocess_yuv_u8(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device uchar* out                        [[buffer(0)]],
    constant PreprocessUniforms& u           [[buffer(1)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    if (gid.x >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float3 rgb = sample_yuv_pixel(y_tex, uv_tex, gid, u);
    float4 v = format_and_normalize(rgb, 1.0f, u);
    write_output_pixel<uchar>(
        out, gid,
        float_to_u8(v.x),
        float_to_u8(v.y),
        float_to_u8(v.z),
        uchar(255u),
        u
    );
}

kernel void fused_preprocess_yuv_f16(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device half* out                         [[buffer(0)]],
    constant PreprocessUniforms& u           [[buffer(1)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    if (gid.x >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float3 rgb = sample_yuv_pixel(y_tex, uv_tex, gid, u);
    float4 v = format_and_normalize(rgb, 1.0f, u);
    write_output_pixel<half>(
        out, gid,
        half(v.x), half(v.y), half(v.z), half(v.w),
        u
    );
}

kernel void fused_preprocess_yuv_f32(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device float* out                        [[buffer(0)]],
    constant PreprocessUniforms& u           [[buffer(1)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    if (gid.x >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float3 rgb = sample_yuv_pixel(y_tex, uv_tex, gid, u);
    float4 v = format_and_normalize(rgb, 1.0f, u);
    write_output_pixel<float>(
        out, gid,
        v.x, v.y, v.z, v.w,
        u
    );
}

kernel void fused_preprocess_bgra_u8(
    texture2d<float, access::sample> bgra_tex [[texture(0)]],
    device uchar* out                         [[buffer(0)]],
    constant PreprocessUniforms& u            [[buffer(1)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    if (gid.x >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float4 rgba = sample_bgra_pixel(bgra_tex, gid, u);
    float4 v = format_and_normalize(rgba.rgb, rgba.a, u);
    write_output_pixel<uchar>(
        out, gid,
        float_to_u8(v.x),
        float_to_u8(v.y),
        float_to_u8(v.z),
        uchar(clamp(floor(v.w * 255.0f + 0.5f), 0.0f, 255.0f)),
        u
    );
}

kernel void fused_preprocess_bgra_f16(
    texture2d<float, access::sample> bgra_tex [[texture(0)]],
    device half* out                          [[buffer(0)]],
    constant PreprocessUniforms& u            [[buffer(1)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    if (gid.x >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float4 rgba = sample_bgra_pixel(bgra_tex, gid, u);
    float4 v = format_and_normalize(rgba.rgb, rgba.a, u);
    write_output_pixel<half>(
        out, gid,
        half(v.x), half(v.y), half(v.z), half(v.w),
        u
    );
}

kernel void fused_preprocess_bgra_f32(
    texture2d<float, access::sample> bgra_tex [[texture(0)]],
    device float* out                         [[buffer(0)]],
    constant PreprocessUniforms& u            [[buffer(1)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    if (gid.x >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float4 rgba = sample_bgra_pixel(bgra_tex, gid, u);
    float4 v = format_and_normalize(rgba.rgb, rgba.a, u);
    write_output_pixel<float>(
        out, gid,
        v.x, v.y, v.z, v.w,
        u
    );
}

// -----------------------------------------------------------------------------
// Vectorized 4-pixel-per-thread Compute Kernels (for 1x1 bilinear, dst_w % 4 == 0,
// dst_elem_offset % 4 == 0): coalesced 32-bit/128-bit stores for 4K/1080p throughput!
// -----------------------------------------------------------------------------

kernel void fused_preprocess_yuv_u8_vec4(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device uchar* out                        [[buffer(0)]],
    constant PreprocessUniforms& u           [[buffer(1)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    uint x0 = gid.x * 4u;
    if (x0 >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float2 inv_dst = u.inv_params.xy;
    float ty = (float(gid.y) + 0.5f) * inv_dst.y;
    float vy_y = clamp(fma(ty, u.y_uv_rect.w, u.y_uv_rect.y), u.y_uv_clamp.y, u.y_uv_clamp.w);
    float vy_c = clamp(fma(ty, u.c_uv_rect.w, u.c_uv_rect.y), u.c_uv_clamp.y, u.c_uv_clamp.w);

    float dx_y = u.y_uv_rect.z * inv_dst.x;
    float dx_c = u.c_uv_rect.z * inv_dst.x;
    float x0_f = float(x0) + 0.5f;
    float bx_y = fma(x0_f, dx_y, u.y_uv_rect.x);
    float bx_c = fma(x0_f, dx_c, u.c_uv_rect.x);

    uchar r[4], g[4], b[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float vx_y = clamp(fma(float(i), dx_y, bx_y), u.y_uv_clamp.x, u.y_uv_clamp.z);
        float vx_c = clamp(fma(float(i), dx_c, bx_c), u.c_uv_clamp.x, u.c_uv_clamp.z);
        float y_raw = y_tex.sample(kLinearSampler, float2(vx_y, vy_y)).r;
        float2 uv_raw = uv_tex.sample(kLinearSampler, float2(vx_c, vy_c)).rg;
        float3 rgb = yuv_to_rgb(y_raw, uv_raw, u);
        float4 v = format_and_normalize(rgb, 1.0f, u);
        r[i] = float_to_u8(v.x);
        g[i] = float_to_u8(v.y);
        b[i] = float_to_u8(v.z);
    }

    ulong pix = ulong(gid.y) * ulong(u.dst_width) + ulong(x0);
    if (!kLayoutNCHW) {
        if (kPixelFormat == 2u) {
            device uchar4* out4 = reinterpret_cast<device uchar4*>(out + u.dst_elem_offset + pix * 4ul);
            out4[0] = uchar4(r[0], g[0], b[0], 255u);
            out4[1] = uchar4(r[1], g[1], b[1], 255u);
            out4[2] = uchar4(r[2], g[2], b[2], 255u);
            out4[3] = uchar4(r[3], g[3], b[3], 255u);
        } else {
            // Pack 4 RGB/BGR pixels (12 bytes) into 3 aligned uint32 stores!
            device uint* out32 = reinterpret_cast<device uint*>(out + u.dst_elem_offset + pix * 3ul);
            out32[0] = uint(r[0]) | (uint(g[0]) << 8) | (uint(b[0]) << 16) | (uint(r[1]) << 24);
            out32[1] = uint(g[1]) | (uint(b[1]) << 8) | (uint(r[2]) << 16) | (uint(g[2]) << 24);
            out32[2] = uint(b[2]) | (uint(r[3]) << 8) | (uint(g[3]) << 16) | (uint(b[3]) << 24);
        }
    } else {
        ulong plane_stride = ulong(u.dst_width) * ulong(u.dst_height);
        ulong base = u.dst_elem_offset + pix;
        *reinterpret_cast<device uchar4*>(out + base + 0ul * plane_stride) = uchar4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<device uchar4*>(out + base + 1ul * plane_stride) = uchar4(g[0], g[1], g[2], g[3]);
        *reinterpret_cast<device uchar4*>(out + base + 2ul * plane_stride) = uchar4(b[0], b[1], b[2], b[3]);
        if (kPixelFormat == 2u) {
            *reinterpret_cast<device uchar4*>(out + base + 3ul * plane_stride) = uchar4(255u, 255u, 255u, 255u);
        }
    }
}

kernel void fused_preprocess_yuv_f16_vec4(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device half* out                         [[buffer(0)]],
    constant PreprocessUniforms& u           [[buffer(1)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    uint x0 = gid.x * 4u;
    if (x0 >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float2 inv_dst = u.inv_params.xy;
    float ty = (float(gid.y) + 0.5f) * inv_dst.y;
    float vy_y = clamp(fma(ty, u.y_uv_rect.w, u.y_uv_rect.y), u.y_uv_clamp.y, u.y_uv_clamp.w);
    float vy_c = clamp(fma(ty, u.c_uv_rect.w, u.c_uv_rect.y), u.c_uv_clamp.y, u.c_uv_clamp.w);

    float dx_y = u.y_uv_rect.z * inv_dst.x;
    float dx_c = u.c_uv_rect.z * inv_dst.x;
    float x0_f = float(x0) + 0.5f;
    float bx_y = fma(x0_f, dx_y, u.y_uv_rect.x);
    float bx_c = fma(x0_f, dx_c, u.c_uv_rect.x);

    half r[4], g[4], b[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float vx_y = clamp(fma(float(i), dx_y, bx_y), u.y_uv_clamp.x, u.y_uv_clamp.z);
        float vx_c = clamp(fma(float(i), dx_c, bx_c), u.c_uv_clamp.x, u.c_uv_clamp.z);
        float y_raw = y_tex.sample(kLinearSampler, float2(vx_y, vy_y)).r;
        float2 uv_raw = uv_tex.sample(kLinearSampler, float2(vx_c, vy_c)).rg;
        float3 rgb = yuv_to_rgb(y_raw, uv_raw, u);
        float4 v = format_and_normalize(rgb, 1.0f, u);
        r[i] = half(v.x);
        g[i] = half(v.y);
        b[i] = half(v.z);
    }

    ulong pix = ulong(gid.y) * ulong(u.dst_width) + ulong(x0);
    if (!kLayoutNCHW) {
        if (kPixelFormat == 2u) {
            device half4* out4 = reinterpret_cast<device half4*>(out + u.dst_elem_offset + pix * 4ul);
            out4[0] = half4(r[0], g[0], b[0], half(1.0h));
            out4[1] = half4(r[1], g[1], b[1], half(1.0h));
            out4[2] = half4(r[2], g[2], b[2], half(1.0h));
            out4[3] = half4(r[3], g[3], b[3], half(1.0h));
        } else {
            device half4* out4 = reinterpret_cast<device half4*>(out + u.dst_elem_offset + pix * 3ul);
            out4[0] = half4(r[0], g[0], b[0], r[1]);
            out4[1] = half4(g[1], b[1], r[2], g[2]);
            out4[2] = half4(b[2], r[3], g[3], b[3]);
        }
    } else {
        ulong plane_stride = ulong(u.dst_width) * ulong(u.dst_height);
        ulong base = u.dst_elem_offset + pix;
        *reinterpret_cast<device half4*>(out + base + 0ul * plane_stride) = half4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<device half4*>(out + base + 1ul * plane_stride) = half4(g[0], g[1], g[2], g[3]);
        *reinterpret_cast<device half4*>(out + base + 2ul * plane_stride) = half4(b[0], b[1], b[2], b[3]);
        if (kPixelFormat == 2u) {
            *reinterpret_cast<device half4*>(out + base + 3ul * plane_stride) = half4(1.0h, 1.0h, 1.0h, 1.0h);
        }
    }
}

kernel void fused_preprocess_yuv_f32_vec4(
    texture2d<float, access::sample> y_tex   [[texture(0)]],
    texture2d<float, access::sample> uv_tex  [[texture(1)]],
    device float* out                        [[buffer(0)]],
    constant PreprocessUniforms& u           [[buffer(1)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    uint x0 = gid.x * 4u;
    if (x0 >= u.dst_width || gid.y >= u.dst_height) {
        return;
    }
    float2 inv_dst = u.inv_params.xy;
    float ty = (float(gid.y) + 0.5f) * inv_dst.y;
    float vy_y = clamp(fma(ty, u.y_uv_rect.w, u.y_uv_rect.y), u.y_uv_clamp.y, u.y_uv_clamp.w);
    float vy_c = clamp(fma(ty, u.c_uv_rect.w, u.c_uv_rect.y), u.c_uv_clamp.y, u.c_uv_clamp.w);

    float dx_y = u.y_uv_rect.z * inv_dst.x;
    float dx_c = u.c_uv_rect.z * inv_dst.x;
    float x0_f = float(x0) + 0.5f;
    float bx_y = fma(x0_f, dx_y, u.y_uv_rect.x);
    float bx_c = fma(x0_f, dx_c, u.c_uv_rect.x);

    float r[4], g[4], b[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float vx_y = clamp(fma(float(i), dx_y, bx_y), u.y_uv_clamp.x, u.y_uv_clamp.z);
        float vx_c = clamp(fma(float(i), dx_c, bx_c), u.c_uv_clamp.x, u.c_uv_clamp.z);
        float y_raw = y_tex.sample(kLinearSampler, float2(vx_y, vy_y)).r;
        float2 uv_raw = uv_tex.sample(kLinearSampler, float2(vx_c, vy_c)).rg;
        float3 rgb = yuv_to_rgb(y_raw, uv_raw, u);
        float4 v = format_and_normalize(rgb, 1.0f, u);
        r[i] = v.x;
        g[i] = v.y;
        b[i] = v.z;
    }

    ulong pix = ulong(gid.y) * ulong(u.dst_width) + ulong(x0);
    if (!kLayoutNCHW) {
        if (kPixelFormat == 2u) {
            device float4* out4 = reinterpret_cast<device float4*>(out + u.dst_elem_offset + pix * 4ul);
            out4[0] = float4(r[0], g[0], b[0], 1.0f);
            out4[1] = float4(r[1], g[1], b[1], 1.0f);
            out4[2] = float4(r[2], g[2], b[2], 1.0f);
            out4[3] = float4(r[3], g[3], b[3], 1.0f);
        } else {
            device float4* out4 = reinterpret_cast<device float4*>(out + u.dst_elem_offset + pix * 3ul);
            out4[0] = float4(r[0], g[0], b[0], r[1]);
            out4[1] = float4(g[1], b[1], r[2], g[2]);
            out4[2] = float4(b[2], r[3], g[3], b[3]);
        }
    } else {
        ulong plane_stride = ulong(u.dst_width) * ulong(u.dst_height);
        ulong base = u.dst_elem_offset + pix;
        *reinterpret_cast<device float4*>(out + base + 0ul * plane_stride) = float4(r[0], r[1], r[2], r[3]);
        *reinterpret_cast<device float4*>(out + base + 1ul * plane_stride) = float4(g[0], g[1], g[2], g[3]);
        *reinterpret_cast<device float4*>(out + base + 2ul * plane_stride) = float4(b[0], b[1], b[2], b[3]);
        if (kPixelFormat == 2u) {
            *reinterpret_cast<device float4*>(out + base + 3ul * plane_stride) = float4(1.0f, 1.0f, 1.0f, 1.0f);
        }
    }
}
