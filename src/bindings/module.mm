#include <algorithm>
#include <array>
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
        numel *= d;
    }

    TensorDesc desc;
    desc.shape = shape;
    desc.strides.resize(shape.size(), 1);
    int64_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        desc.strides[i] = stride;
        stride *= std::max<int64_t>(1, shape[i]);
    }
    desc.dtype = dtype;
    desc.format = format;
    desc.layout = layout;
    desc.byte_offset = 0;
    desc.nbytes = static_cast<size_t>(numel) * dtype_size(dtype);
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
    nb::class_<NormalizeParams>(m, "NormalizeParams")
        .def(nb::init<>())
        .def(
            "__init__",
            [](NormalizeParams* self,
               std::array<float, 3> mean,
               std::array<float, 3> std_dev,
               bool enabled) {
                new (self) NormalizeParams{mean, std_dev, enabled};
            },
            nb::arg("mean") = std::array<float, 3>{0.0f, 0.0f, 0.0f},
            nb::arg("std") = std::array<float, 3>{1.0f, 1.0f, 1.0f},
            nb::arg("enabled") = false)
        .def_rw("mean", &NormalizeParams::mean)
        .def_rw("std", &NormalizeParams::std)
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
                new (self) PreprocessConfig{
                    width, height, format, dtype, layout, color_space, resize_mode, normalize,
                    auto_rotate, rotation};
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
        .def_rw("width", &PreprocessConfig::width)
        .def_rw("height", &PreprocessConfig::height)
        .def_rw("format", &PreprocessConfig::format)
        .def_rw("dtype", &PreprocessConfig::dtype)
        .def_rw("layout", &PreprocessConfig::layout)
        .def_rw("color_space", &PreprocessConfig::color_space)
        .def_rw("resize_mode", &PreprocessConfig::resize_mode)
        .def_rw("normalize", &PreprocessConfig::normalize)
        .def_rw("auto_rotate", &PreprocessConfig::auto_rotate)
        .def_rw("rotation", &PreprocessConfig::rotation)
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
                << "', is_hdr_10bit=" << (self.is_hdr_10bit ? "True" : "False")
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
        .def("__repr__", [](const PoolStats& self) {
            std::ostringstream oss;
            oss << "PoolStats(total_slots=" << self.total_slots
                << ", active_slots=" << self.active_slots
                << ", reclaimed_count=" << self.reclaimed_count
                << ", allocated_count=" << self.allocated_count
                << ", total_bytes=" << self.total_bytes << ")";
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
        .def("current_frame_index", &StreamDecoder::current_frame_index)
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
        "Set the soft maximum slot cap for the global DualGateBufferPool.");

    m.def("_debug_create_tensor",
          &debug_create_tensor,
          nb::arg("shape"),
          nb::arg("dtype") = DType::FLOAT32,
          nb::arg("format") = PixelFormat::RGB,
          nb::arg("layout") = Layout::HWC,
          nb::arg("device") = Device::METAL,
          "Internal helper: allocate a zero-initialized pooled MetalTensor for DLPack/pool testing.");
}
