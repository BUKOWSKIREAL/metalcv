#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "metalcv/decoder.hpp"
#include "metalcv/metalcv.hpp"

namespace metalcv {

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

bool VideoCapture::seek_msec(double msec) {
    if (!impl_) return false;
    return impl_->decoder.seek_msec(msec);
}

void VideoCapture::release() {
    if (impl_) {
        impl_->decoder.close();
    }
}

VideoInfo VideoCapture::info() const {
    return impl_ ? impl_->decoder.info() : VideoInfo{};
}

PreprocessConfig VideoCapture::config() const {
    return impl_ ? impl_->decoder.config() : PreprocessConfig{};
}

int64_t VideoCapture::current_frame_index() const noexcept {
    return impl_ ? impl_->decoder.current_frame_index() : 0;
}

double VideoCapture::current_pos_msec() const noexcept {
    return impl_ ? impl_->decoder.current_pos_msec() : 0.0;
}

std::pair<double, double> VideoCapture::frame_timestamp(int64_t frame_idx) const {
    if (!impl_) {
        throw std::runtime_error("VideoCapture is not opened");
    }
    return impl_->decoder.frame_timestamp(frame_idx);
}

std::string VideoCapture::last_error() const {
    return impl_ ? impl_->decoder.last_error() : std::string{};
}

// ---------------------------------------------------------------------------
// VideoReader (PIMPL facade over RandomAccessDecoder)
// ---------------------------------------------------------------------------
struct VideoReader::Impl {
    RandomAccessDecoder decoder;
    mutable std::mutex cfg_mutex;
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
    require_valid_preprocess_config(default_cfg);
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    {
        std::lock_guard<std::mutex> lk(impl_->cfg_mutex);
        impl_->default_cfg = default_cfg;
    }
    return impl_->decoder.open(path);
}

bool VideoReader::is_opened() const noexcept {
    return impl_ && impl_->decoder.is_opened();
}

int64_t VideoReader::size() const noexcept {
    return impl_ ? impl_->decoder.frame_count() : 0;
}

VideoInfo VideoReader::info() const {
    return impl_ ? impl_->decoder.info() : VideoInfo{};
}

PreprocessConfig VideoReader::default_config() const {
    if (!impl_) return PreprocessConfig{};
    std::lock_guard<std::mutex> lk(impl_->cfg_mutex);
    return impl_->default_cfg;
}

Batch VideoReader::get_batch(const std::vector<int64_t>& indices) {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    return get_batch(indices, default_config());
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

std::pair<double, double> VideoReader::frame_timestamp(int64_t index) const {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    return impl_->decoder.frame_timestamp(index);
}

std::vector<std::pair<double, double>> VideoReader::frame_timestamps(
    const std::vector<int64_t>& indices) const {
    if (!impl_) {
        throw std::runtime_error("VideoReader is not opened");
    }
    return impl_->decoder.frame_timestamps(indices);
}

void VideoReader::close() {
    if (impl_) {
        impl_->decoder.close();
    }
}

std::string VideoReader::last_error() const {
    return impl_ ? impl_->decoder.last_error() : std::string{};
}

}  // namespace metalcv
