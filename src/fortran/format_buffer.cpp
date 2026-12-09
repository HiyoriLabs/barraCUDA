#include "fortran/format_buffer.hpp"

#include <cstdio>
#include <cstring>

namespace barracuda::fortran::detail {

namespace {

constexpr std::size_t kDefaultLength = 512;
// fbuf_flush_list writes nothing until the buffer holds this much.
constexpr std::size_t kListFlushLimit = 524288;
// fbuf_getc reads ahead this many bytes, an average line.
constexpr std::size_t kRefillLength = 80;

}  // namespace

FormatBuffer::FormatBuffer(std::size_t length) : buf_(length == 0 ? kDefaultLength : length) {}

std::ptrdiff_t FormatBuffer::reset(Stream& stream, Mode mode) {
    std::ptrdiff_t seekval = 0;
    (void)flush(stream, mode);
    if (mode == Mode::kReading && act_ > pos_) {
        seekval = -static_cast<std::ptrdiff_t>(act_ - pos_);
    }
    act_ = pos_ = 0;
    return seekval;
}

char* FormatBuffer::alloc(std::size_t length) {
    if (pos_ + length > buf_.size()) {
        buf_.resize(((pos_ + length) / buf_.size() + 1) * buf_.size());
    }
    char* dest = buf_.data() + pos_;
    pos_ += length;
    if (pos_ > act_) {
        act_ = pos_;
    }
    return dest;
}

int FormatBuffer::flush(Stream& stream, Mode mode) {
    if (mode == Mode::kWriting && pos_ > 0) {
        if (stream.write(buf_.data(), static_cast<std::int64_t>(pos_)) < 0) {
            return -1;
        }
    }
    // Bytes after the position survive: a nonadvancing write that tabbed
    // back, or bytes read past the end of the record.
    if (act_ > pos_ && pos_ > 0) {
        std::memmove(buf_.data(), buf_.data() + pos_, act_ - pos_);
    }
    act_ -= pos_;
    pos_ = 0;
    return 0;
}

int FormatBuffer::flush_list(Stream& stream, Mode mode) {
    if (pos_ < kListFlushLimit) {
        return 0;
    }
    if (mode == Mode::kListWriting) {
        if (stream.write(buf_.data(), static_cast<std::int64_t>(pos_)) < 0) {
            return -1;
        }
    }
    if (act_ > pos_) {
        std::memmove(buf_.data(), buf_.data() + pos_, act_ - pos_);
    }
    act_ -= pos_;
    pos_ = 0;
    return 0;
}

std::ptrdiff_t FormatBuffer::seek(std::ptrdiff_t offset, int whence) {
    switch (whence) {
        case SEEK_SET:
            break;
        case SEEK_CUR:
            offset += static_cast<std::ptrdiff_t>(pos_);
            break;
        case SEEK_END:
            offset += static_cast<std::ptrdiff_t>(act_);
            break;
        default:
            return -1;
    }
    if (offset < 0 || offset > static_cast<std::ptrdiff_t>(act_)) {
        return -1;
    }
    pos_ = static_cast<std::size_t>(offset);
    return offset;
}

char* FormatBuffer::read(Stream& stream, std::size_t* length) {
    const std::size_t oldact = act_;
    const std::size_t oldpos = pos_;
    std::int64_t readlen = 0;
    char* ptr = alloc(*length);
    pos_ = oldpos;
    if (oldpos + *length > oldact) {
        readlen =
            stream.read(buf_.data() + oldact, static_cast<std::int64_t>(oldpos + *length - oldact));
        if (readlen < 0) {
            return nullptr;
        }
        *length = oldact - oldpos + static_cast<std::size_t>(readlen);
    }
    act_ = oldact + static_cast<std::size_t>(readlen);
    return ptr;
}

int FormatBuffer::getc(Stream& stream) {
    if (pos_ < act_) {
        return static_cast<unsigned char>(buf_[pos_++]);
    }
    std::size_t nread = kRefillLength;
    const char* p = read(stream, &nread);
    if (p != nullptr && nread > 0) {
        return static_cast<unsigned char>(buf_[pos_++]);
    }
    return EOF;
}

}  // namespace barracuda::fortran::detail
