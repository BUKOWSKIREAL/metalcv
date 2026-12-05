#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "metalcv/decoder.hpp"
#include "metalcv/metalcv.hpp"

namespace metalcv {

namespace {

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

}  // namespace

// ---------------------------------------------------------------------------
// VideoCapture (PIMPL facade over StreamDecoder)
// ---------------------------------------------------------------------------
struct VideoCapture::Impl {
    StreamDecoder decoder;
};

VideoCapture::VideoCapture() : impl_(std::make_unique<Impl>()) {}

VideoCapture::VideoCapture(const std::string& path,
                           const PreprocessConfig& cfg,
                           int32_t prefetch_depth)
    : impl_(std::make_unique<Impl>()) {
    open(path, cfg, prefetch_depth);
}

VideoCapture::~VideoCapture() = default;
VideoCapture::VideoCapture(VideoCapture&&) noexcept = default;
VideoCapture& VideoCapture::operator=(VideoCapture&&) noexcept = default;

bool VideoCapture::open(const std::string& path,
                        const PreprocessConfig& cfg,
                        int32_t prefetch_depth) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->decoder.open(path, cfg, prefetch_depth);
}

bool VideoCapture::is_opened() const noexcept {
    return impl_ && impl_->decoder.is_opened();
}

bool VideoCapture::read(Frame& out_frame) {
    if (!impl_) {
        out_frame = Frame{};
        return false;
    }
    std::shared_ptr<BufferSlot> slot;
    TensorDesc desc;
    if (!impl_->decoder.read_next(slot, desc)) {
        out_frame = Frame{};
        return false;
    }
    out_frame = Frame(std::move(slot), std::move(desc));
    return true;
}

bool VideoCapture::seek(int64_t frame_idx) {
    if (!impl_) return false;
    return impl_->decoder.seek_frame(frame_idx);
}

void VideoCapture::release() {
    if (impl_) {
        impl_->decoder.close();
    }
}

const VideoInfo& VideoCapture::info() const {
    return impl_ ? impl_->decoder.info() : empty_video_info();
}

const PreprocessConfig& VideoCapture::config() const {
    return impl_ ? impl_->decoder.config() : empty_config();
}

int64_t VideoCapture::current_frame_index() const noexcept {
    return impl_ ? impl_->decoder.current_frame_index() : 0;
}

const std::string& VideoCapture::last_error() const noexcept {
    return impl_ ? impl_->decoder.last_error() : empty_string();
}

// ---------------------------------------------------------------------------
// VideoReader (PIMPL facade over RandomAccessDecoder)
// ---------------------------------------------------------------------------
struct VideoReader::Impl {
    RandomAccessDecoder decoder;
    PreprocessConfig default_cfg{};
};

VideoReader::VideoReader() : impl_(std::make_unique<Impl>()) {}

VideoReader::VideoReader(const std::string& path, const PreprocessConfig& default_cfg)
    : impl_(std::make_unique<Impl>()) {
    open(path, default_cfg);
}

VideoReader::~VideoReader() = default;
VideoReader::VideoReader(VideoReader&&) noexcept = default;
VideoReader& VideoReader::operator=(VideoReader&&) noexcept = default;

bool VideoReader::open(const std::string& path, const PreprocessConfig& default_cfg) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    impl_->default_cfg = default_cfg;
    return impl_->decoder.open(path);
}

bool VideoReader::is_opened() const noexcept {
    return impl_ && impl_->decoder.is_opened();
}

int64_t VideoReader::size() const noexcept {
    return impl_ ? impl_->decoder.frame_count() : 0;
}

const VideoInfo& VideoReader::info() const {
    return impl_ ? impl_->decoder.info() : empty_video_info();
}

const PreprocessConfig& VideoReader::default_config() const {
    return impl_ ? impl_->default_cfg : empty_config();
}

Batch VideoReader::get_batch(const std::vector<int64_t>& indices) {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    return get_batch(indices, impl_->default_cfg);
}

Batch VideoReader::get_batch(const std::vector<int64_t>& indices, const PreprocessConfig& cfg) {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    BatchResult res = impl_->decoder.get_batch(indices, cfg);
    return Batch(std::move(res));
}

Frame VideoReader::get_frame(int64_t index) {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    return get_frame(index, impl_->default_cfg);
}

Frame VideoReader::get_frame(int64_t index, const PreprocessConfig& cfg) {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    BatchResult res = impl_->decoder.get_batch({index}, cfg);
    int32_t out_h = 0;
    int32_t out_w = 0;
    if (res.desc.shape.size() >= 4) {
        if (res.desc.layout == Layout::HWC) {
            out_h = static_cast<int32_t>(res.desc.shape[1]);
            out_w = static_cast<int32_t>(res.desc.shape[2]);
        } else {
            out_h = static_cast<int32_t>(res.desc.shape[2]);
            out_w = static_cast<int32_t>(res.desc.shape[3]);
        }
    }
    TensorDesc frame_desc = TensorDesc::make_frame(
        out_h, out_w, res.desc.format, res.desc.dtype, res.desc.layout, res.desc.device);
    frame_desc.byte_offset = res.desc.byte_offset;
    return Frame(std::move(res.buffer), std::move(frame_desc));
}

void VideoReader::close() {
    if (impl_) {
        impl_->decoder.close();
    }
}

const std::string& VideoReader::last_error() const noexcept {
    return impl_ ? impl_->decoder.last_error() : empty_string();
}

}  // namespace metalcv
