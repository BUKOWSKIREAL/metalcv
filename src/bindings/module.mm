#include <algorithm>
#include <array>
#include <cmath>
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
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "metalcv/buffer_pool.hpp"
#include "metalcv/decoder.hpp"
#include "metalcv/metal_processor.hpp"
#include "metalcv/types.hpp"

namespace nb = nanobind;

namespace metalcv {
namespace bindings {

// Implemented in src/bindings/dlpack_export.mm
void bind_metal_tensor(nb::module_& m);
nb::object make_metal_tensor(std::shared_ptr<BufferSlot> slot, TensorDesc desc);

}  // namespace bindings
}  // namespace metalcv

namespace {

using namespace metalcv;

nb::object debug_create_tensor(const std::vector<int64_t>& shape,
                               DType dtype,
                               PixelFormat format,
                               Layout layout,
                               Device device) {
    int64_t numel = shape.empty() ? 0 : 1;
    for (int64_t d : shape) {
        if (d < 0) {
            throw nb::value_error("shape dimensions must be non-negative");
        }
        if (!checked_mul_i64(numel, d, numel)) {
            throw nb::value_error("shape element count overflows int64");
        }
    }

    TensorDesc desc;
    desc.shape = shape;
    desc.strides.resize(shape.size(), 1);
    int64_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        desc.strides[i] = stride;
        int64_t next_stride = 0;
        if (!checked_mul_i64(stride, std::max<int64_t>(1, shape[i]), next_stride)) {
            throw nb::value_error("tensor stride overflows int64");
        }
        stride = next_stride;
    }
    desc.dtype = dtype;
    desc.format = format;
    desc.layout = layout;
    desc.byte_offset = 0;
    if (!checked_mul_size(static_cast<size_t>(numel), dtype_size(dtype), desc.nbytes)) {
        throw nb::value_error("tensor byte size overflows size_t");
    }
    desc.device = device;

    std::shared_ptr<BufferSlot> slot;
    {
        nb::gil_scoped_release release;
        slot = DualGateBufferPool::shared().acquire(std::max<size_t>(desc.nbytes, 16u));
        if (slot && slot->cpu_data() && desc.nbytes > 0) {
            std::memset(slot->cpu_data(), 0, desc.nbytes);
        }
    }
    if (!slot) {
        throw std::runtime_error("Failed to acquire BufferSlot from DualGateBufferPool");
    }
    return metalcv::bindings::make_metal_tensor(std::move(slot), std::move(desc));
}

}  // namespace

NB_MODULE(_metalcv, m) {
    m.doc() = "Native Apple Silicon zero-copy video decoding and fused Metal preprocessing bindings";

    // -----------------------------------------------------------------------
    // Enums
    // -----------------------------------------------------------------------
    nb::enum_<PixelFormat>(m, "PixelFormat")
        .value("RGB", PixelFormat::RGB)
        .value("BGR", PixelFormat::BGR)
        .value("RGBA", PixelFormat::RGBA);

    nb::enum_<DType>(m, "DType")
        .value("UINT8", DType::UINT8)
        .value("FLOAT16", DType::FLOAT16)
        .value("FLOAT32", DType::FLOAT32);

    nb::enum_<Layout>(m, "Layout")
        .value("HWC", Layout::HWC)
        .value("NCHW", Layout::NCHW);

    nb::enum_<ColorSpace>(m, "ColorSpace")
        .value("SRGB", ColorSpace::SRGB)
        .value("BT2020_HDR", ColorSpace::BT2020_HDR);

    nb::enum_<ResizeMode>(m, "ResizeMode")
        .value("AUTO_ANTIALIAS", ResizeMode::AUTO_ANTIALIAS)
        .value("BILINEAR", ResizeMode::BILINEAR);

    nb::enum_<Device>(m, "Device")
        .value("CPU", Device::CPU)
        .value("METAL", Device::METAL);

    // -----------------------------------------------------------------------
    // Configuration & Telemetry Structs
    // -----------------------------------------------------------------------
    auto validate_mean_arr = [](const std::array<float, 3>& mean) {
        for (float m : mean) {
            if (!std::isfinite(m)) {
                throw nb::value_error("NormalizeParams mean elements must be finite");
            }
        }
    };
    auto validate_std_arr = [](const std::array<float, 3>& std_dev) {
        for (float s : std_dev) {
            if (!std::isfinite(s) || !(s > 0.0f)) {
                throw nb::value_error(
                    "NormalizeParams std elements must be finite and strictly positive");
            }
        }
    };

    nb::class_<NormalizeParams>(m, "NormalizeParams")
        .def(nb::init<>())
        .def(
            "__init__",
            [validate_mean_arr, validate_std_arr](NormalizeParams* self,
                                                  std::array<float, 3> mean,
                                                  std::array<float, 3> std_dev,
                                                  bool enabled) {
                validate_mean_arr(mean);
                validate_std_arr(std_dev);
                new (self) NormalizeParams{mean, std_dev, enabled};
            },
            nb::arg("mean") = std::array<float, 3>{0.0f, 0.0f, 0.0f},
            nb::arg("std") = std::array<float, 3>{1.0f, 1.0f, 1.0f},
            nb::arg("enabled") = false)
        .def_prop_rw(
            "mean",
            [](const NormalizeParams& self) { return self.mean; },
            [validate_mean_arr](NormalizeParams& self, const std::array<float, 3>& mean) {
                validate_mean_arr(mean);
                self.mean = mean;
            })
        .def_prop_rw(
            "std",
            [](const NormalizeParams& self) { return self.std; },
            [validate_std_arr](NormalizeParams& self, const std::array<float, 3>& std_dev) {
                validate_std_arr(std_dev);
                self.std = std_dev;
            })
        .def_rw("enabled", &NormalizeParams::enabled)
        .def("__repr__", [](const NormalizeParams& self) {
            std::ostringstream oss;
            oss << "NormalizeParams(mean=(" << self.mean[0] << ", " << self.mean[1] << ", "
                << self.mean[2] << "), std=(" << self.std[0] << ", " << self.std[1] << ", "
                << self.std[2] << "), enabled=" << (self.enabled ? "True" : "False") << ")";
            return oss.str();
        });

    nb::class_<PreprocessConfig>(m, "PreprocessConfig")
        .def(nb::init<>())
        .def(
            "__init__",
            [](PreprocessConfig* self,
               int32_t width,
               int32_t height,
               PixelFormat format,
               DType dtype,
               Layout layout,
               ColorSpace color_space,
               ResizeMode resize_mode,
               NormalizeParams normalize,
               bool auto_rotate,
               int32_t rotation) {
                PreprocessConfig tmp{
                    width, height, format, dtype, layout, color_space, resize_mode, normalize,
                    auto_rotate, rotation};
                std::string err;
                if (!validate_preprocess_config(tmp, &err)) {
                    throw nb::value_error(err.c_str());
                }
                new (self) PreprocessConfig(tmp);
            },
            nb::arg("width") = 0,
            nb::arg("height") = 0,
            nb::arg("format") = PixelFormat::RGB,
            nb::arg("dtype") = DType::UINT8,
            nb::arg("layout") = Layout::HWC,
            nb::arg("color_space") = ColorSpace::SRGB,
            nb::arg("resize_mode") = ResizeMode::AUTO_ANTIALIAS,
            nb::arg("normalize") = NormalizeParams{},
            nb::arg("auto_rotate") = true,
            nb::arg("rotation") = -1)
        .def_prop_rw(
            "width",
            [](const PreprocessConfig& self) { return self.width; },
            [](PreprocessConfig& self, int32_t w) {
                if (w < 0 || w > kMaxOutputDimension) {
                    throw nb::value_error(
                        "PreprocessConfig width must be in [0, 32768]");
                }
                self.width = w;
            })
        .def_prop_rw(
            "height",
            [](const PreprocessConfig& self) { return self.height; },
            [](PreprocessConfig& self, int32_t h) {
                if (h < 0 || h > kMaxOutputDimension) {
                    throw nb::value_error(
                        "PreprocessConfig height must be in [0, 32768]");
                }
                self.height = h;
            })
        .def_rw("format", &PreprocessConfig::format)
        .def_prop_rw(
            "dtype",
            [](const PreprocessConfig& self) { return self.dtype; },
            [](PreprocessConfig& self, DType dt) {
                if (self.normalize.enabled && dt == DType::UINT8) {
                    throw nb::value_error(
                        "Normalization is not supported with DType.UINT8; use FLOAT16 or FLOAT32");
                }
                self.dtype = dt;
            })
        .def_rw("layout", &PreprocessConfig::layout)
        .def_rw("color_space", &PreprocessConfig::color_space)
        .def_rw("resize_mode", &PreprocessConfig::resize_mode)
        .def_prop_rw(
            "normalize",
            [](const PreprocessConfig& self) { return self.normalize; },
            [validate_mean_arr, validate_std_arr](PreprocessConfig& self,
                                                  const NormalizeParams& norm) {
                validate_mean_arr(norm.mean);
                validate_std_arr(norm.std);
                if (norm.enabled && self.dtype == DType::UINT8) {
                    throw nb::value_error(
                        "Normalization is not supported with DType.UINT8; use FLOAT16 or FLOAT32");
                }
                self.normalize = norm;
            })
        .def_rw("auto_rotate", &PreprocessConfig::auto_rotate)
        .def_prop_rw(
            "rotation",
            [](const PreprocessConfig& self) { return self.rotation; },
            [](PreprocessConfig& self, int32_t rot) {
                if (!is_valid_rotation_setting(rot)) {
                    throw nb::value_error(
                        "PreprocessConfig rotation must be -1 (auto) or one of {0, 90, 180, 270}");
                }
                self.rotation = rot;
            })
        .def("effective_rotation", &PreprocessConfig::effective_rotation, nb::arg("track_rotation"))
        .def(
            "resolve_dimensions",
            [](const PreprocessConfig& self, int32_t src_w, int32_t src_h) {
                int32_t out_w = 0;
                int32_t out_h = 0;
                self.resolve_dimensions(src_w, src_h, out_w, out_h);
                return std::make_pair(out_w, out_h);
            },
            nb::arg("src_w"),
            nb::arg("src_h"))
        .def("frame_elements", &PreprocessConfig::frame_elements, nb::arg("out_w"), nb::arg("out_h"))
        .def("frame_bytes", &PreprocessConfig::frame_bytes, nb::arg("out_w"), nb::arg("out_h"))
        .def("__repr__", [](const PreprocessConfig& self) {
            std::ostringstream oss;
            oss << "PreprocessConfig(width=" << self.width
                << ", height=" << self.height
                << ", format=" << pixel_format_name(self.format)
                << ", dtype=" << dtype_name(self.dtype)
                << ", layout=" << layout_name(self.layout)
                << ", color_space=" << (self.color_space == ColorSpace::SRGB ? "SRGB" : "BT2020_HDR")
                << ", resize_mode="
                << (self.resize_mode == ResizeMode::AUTO_ANTIALIAS ? "AUTO_ANTIALIAS" : "BILINEAR")
                << ", normalize_enabled=" << (self.normalize.enabled ? "True" : "False")
                << ", auto_rotate=" << (self.auto_rotate ? "True" : "False")
                << ", rotation=" << self.rotation << ")";
            return oss.str();
        });

    nb::class_<VideoInfo>(m, "VideoInfo")
        .def(nb::init<>())
        .def_ro("width", &VideoInfo::width)
        .def_ro("height", &VideoInfo::height)
        .def_ro("fps", &VideoInfo::fps)
        .def_ro("frame_count", &VideoInfo::frame_count)
        .def_ro("duration_sec", &VideoInfo::duration_sec)
        .def_ro("codec", &VideoInfo::codec)
        .def_ro("is_10bit", &VideoInfo::is_10bit)
        .def_ro("is_hdr", &VideoInfo::is_hdr)
        .def_ro("is_hdr_10bit", &VideoInfo::is_hdr_10bit)
        .def_ro("has_hardware_decode", &VideoInfo::has_hardware_decode)
        .def_ro("rotation", &VideoInfo::rotation)
        .def("__repr__", [](const VideoInfo& self) {
            std::ostringstream oss;
            oss << "VideoInfo(width=" << self.width
                << ", height=" << self.height
                << ", fps=" << self.fps
                << ", frame_count=" << self.frame_count
                << ", duration_sec=" << self.duration_sec
                << ", codec='" << self.codec
                << "', is_10bit=" << (self.is_10bit ? "True" : "False")
                << ", is_hdr=" << (self.is_hdr ? "True" : "False")
                << ", is_hdr_10bit=" << (self.is_hdr_10bit ? "True" : "False")
                << ", has_hardware_decode=" << (self.has_hardware_decode ? "True" : "False")
                << ", rotation=" << self.rotation << ")";
            return oss.str();
        });

    nb::class_<CodecSupport>(m, "CodecSupport")
        .def(nb::init<>())
        .def_ro("h264", &CodecSupport::h264)
        .def_ro("hevc", &CodecSupport::hevc)
        .def_ro("av1", &CodecSupport::av1)
        .def_ro("vp9", &CodecSupport::vp9)
        .def("__repr__", [](const CodecSupport& self) {
            std::ostringstream oss;
            oss << "CodecSupport(h264=" << (self.h264 ? "True" : "False")
                << ", hevc=" << (self.hevc ? "True" : "False")
                << ", av1=" << (self.av1 ? "True" : "False")
                << ", vp9=" << (self.vp9 ? "True" : "False") << ")";
            return oss.str();
        });

    nb::class_<PoolStats>(m, "PoolStats")
        .def(nb::init<>())
        .def_ro("total_slots", &PoolStats::total_slots)
        .def_ro("active_slots", &PoolStats::active_slots)
        .def_ro("reclaimed_count", &PoolStats::reclaimed_count)
        .def_ro("allocated_count", &PoolStats::allocated_count)
        .def_ro("total_bytes", &PoolStats::total_bytes)
        .def_ro("idle_bytes", &PoolStats::idle_bytes)
        .def("__repr__", [](const PoolStats& self) {
            std::ostringstream oss;
            oss << "PoolStats(total_slots=" << self.total_slots
                << ", active_slots=" << self.active_slots
                << ", reclaimed_count=" << self.reclaimed_count
                << ", allocated_count=" << self.allocated_count
                << ", total_bytes=" << self.total_bytes
                << ", idle_bytes=" << self.idle_bytes << ")";
            return oss.str();
        });

    // -----------------------------------------------------------------------
    // MetalTensor (DLPack v1.0 + Buffer Protocol)
    // -----------------------------------------------------------------------
    metalcv::bindings::bind_metal_tensor(m);

    // -----------------------------------------------------------------------
    // StreamDecoder (Sequential AVAssetReader + Prefetch + Metal)
    // -----------------------------------------------------------------------
    nb::class_<StreamDecoder>(m, "StreamDecoder")
        .def(nb::init<>())
        .def("open",
             &StreamDecoder::open,
             nb::arg("path"),
             nb::arg("cfg") = PreprocessConfig{},
             nb::arg("prefetch_depth") = 4,
             nb::call_guard<nb::gil_scoped_release>(),
             "Open a video file for sequential hardware-accelerated decoding.")
        .def("info", &StreamDecoder::info, nb::rv_policy::copy)
        .def("config", &StreamDecoder::config, nb::rv_policy::copy)
        .def(
            "read_next",
            [](StreamDecoder& self, Device device) -> nb::object {
                std::shared_ptr<BufferSlot> slot;
                TensorDesc desc;
                bool ok = false;
                {
                    nb::gil_scoped_release release;
                    ok = self.read_next(slot, desc);
                }
                if (!ok || !slot) {
                    return nb::none();
                }
                desc.device = device;
                return metalcv::bindings::make_metal_tensor(std::move(slot), std::move(desc));
            },
            nb::arg("device") = Device::METAL,
            "Read the next preprocessed frame as a zero-copy MetalTensor, or None at EOF.")
        .def("seek_frame",
             &StreamDecoder::seek_frame,
             nb::arg("frame_idx"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Seek to a 0-based frame index and restart background prefetching.")
        .def("seek_msec",
             &StreamDecoder::seek_msec,
             nb::arg("msec"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Seek to a presentation timestamp in milliseconds (VFR- and edit-list-aware).")
        .def("current_frame_index", &StreamDecoder::current_frame_index)
        .def("current_pos_msec", &StreamDecoder::current_pos_msec)
        .def("frame_timestamp",
             &StreamDecoder::frame_timestamp,
             nb::arg("frame_idx"),
             "Return (start_sec, end_sec) presentation timestamp for a visible frame index.")
        .def("close",
             &StreamDecoder::close,
             nb::call_guard<nb::gil_scoped_release>(),
             "Stop prefetching and release native decoder resources.")
        .def("is_opened", &StreamDecoder::is_opened)
        .def("last_error", &StreamDecoder::last_error);

    // -----------------------------------------------------------------------
    // RandomAccessDecoder (AVSampleCursor + VTDecompressionSession + Metal)
    // -----------------------------------------------------------------------
    nb::class_<RandomAccessDecoder>(m, "RandomAccessDecoder")
        .def(nb::init<>())
        .def("open",
             &RandomAccessDecoder::open,
             nb::arg("path"),
             nb::call_guard<nb::gil_scoped_release>(),
             "Open a video file and index presentation/decode frame metadata.")
        .def("info", &RandomAccessDecoder::info, nb::rv_policy::copy)
        .def("frame_count", &RandomAccessDecoder::frame_count)
        .def("frame_timestamp",
             &RandomAccessDecoder::frame_timestamp,
             nb::arg("index"),
             "Return (start_sec, end_sec) presentation timestamp for a visible frame index.")
        .def("frame_timestamps",
             &RandomAccessDecoder::frame_timestamps,
             nb::arg("indices"),
             "Return list of (start_sec, end_sec) presentation timestamps for visible frame indices.")
        .def(
            "get_batch",
            [](RandomAccessDecoder& self,
               const std::vector<int64_t>& indices,
               const PreprocessConfig& cfg,
               Device device) -> nb::object {
                BatchResult result;
                {
                    nb::gil_scoped_release release;
                    result = self.get_batch(indices, cfg);
                }
                if (!result.buffer && result.desc.nbytes == 0) {
                    nb::gil_scoped_release release;
                    result.buffer = DualGateBufferPool::shared().acquire(16u);
                }
                if (!result.buffer) {
                    throw std::runtime_error("RandomAccessDecoder returned null batch buffer");
                }
                result.desc.device = device;
                return metalcv::bindings::make_metal_tensor(
                    std::move(result.buffer), std::move(result.desc));
            },
            nb::arg("indices"),
            nb::arg("cfg") = PreprocessConfig{},
            nb::arg("device") = Device::METAL,
            "Decode arbitrary frame indices into a single contiguous zero-copy MetalTensor.")
        .def("close",
             &RandomAccessDecoder::close,
             nb::call_guard<nb::gil_scoped_release>(),
             "Release VideoToolbox decompression session and asset handles.")
        .def("is_opened", &RandomAccessDecoder::is_opened)
        .def("last_error", &RandomAccessDecoder::last_error);

    // -----------------------------------------------------------------------
    // Module-level Codec Probe & Buffer Pool Telemetry Functions
    // -----------------------------------------------------------------------
    m.def("probe_codecs",
          &probe_codec_support,
          nb::call_guard<nb::gil_scoped_release>(),
          "Probe hardware VideoToolbox decode support for H.264, HEVC, AV1, and VP9.");

    m.def(
        "pool_stats",
        []() { return DualGateBufferPool::shared().stats(); },
        "Return global DualGateBufferPool telemetry statistics.");

    m.def(
        "pool_trim",
        []() { DualGateBufferPool::shared().trim(); },
        nb::call_guard<nb::gil_scoped_release>(),
        "Release currently reclaimable idle slots in the global DualGateBufferPool.");

    m.def(
        "pool_set_soft_max_slots",
        [](size_t max_slots) { DualGateBufferPool::shared().set_soft_max_slots(max_slots); },
        nb::arg("max_slots"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Set the soft maximum slot cap for the global DualGateBufferPool.");

    m.def(
        "pool_soft_max_slots",
        []() { return DualGateBufferPool::shared().soft_max_slots(); },
        "Return the soft maximum slot cap for the global DualGateBufferPool.");

    m.def(
        "pool_set_soft_max_idle_bytes",
        [](size_t max_idle_bytes) {
            DualGateBufferPool::shared().set_soft_max_idle_bytes(max_idle_bytes);
        },
        nb::arg("max_idle_bytes"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Set the soft maximum reclaimable idle byte budget for the global DualGateBufferPool.");

    m.def(
        "pool_soft_max_idle_bytes",
        []() { return DualGateBufferPool::shared().soft_max_idle_bytes(); },
        "Return the soft maximum reclaimable idle byte budget for the global DualGateBufferPool.");

    m.def(
        "pool_max_buffer_bytes",
        []() { return DualGateBufferPool::shared().max_buffer_bytes(); },
        "Return the maximum single MTLBuffer allocation size supported by the Metal device.");

    m.def("_debug_create_tensor",
          &debug_create_tensor,
          nb::arg("shape"),
          nb::arg("dtype") = DType::FLOAT32,
          nb::arg("format") = PixelFormat::RGB,
          nb::arg("layout") = Layout::HWC,
          nb::arg("device") = Device::METAL,
          "Internal helper: allocate a zero-initialized pooled MetalTensor for DLPack/pool testing.");

    m.def(
        "_debug_set_pool_fail_next_allocs",
        [](int32_t count) { DualGateBufferPool::shared().debug_set_fail_next_allocs(count); },
        nb::arg("count"),
        "Internal test hook: inject allocation failures on the next `count` pool acquire() calls.");

    m.def(
        "_debug_inject_metal_error",
        [](int32_t count, const std::string& msg) {
            MetalProcessor::shared().debug_inject_completion_error(count, msg);
        },
        nb::arg("count"),
        nb::arg("message") = "Injected Metal command buffer error",
        "Internal test hook: inject an async Metal command buffer error on the next `count` tickets.");
}
