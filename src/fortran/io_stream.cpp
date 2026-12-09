#include "fortran/io_stream.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>

namespace barracuda::fortran::detail {

namespace {

// libgfortran transfers at most 2 GB less 4 kB per system call.
constexpr std::int64_t kMaxChunk = 2147479552;
constexpr std::size_t kFormattedBufferSize = 8192;
constexpr std::size_t kUnformattedBufferSize = std::size_t{128} * 1024;

}  // namespace

std::int64_t RawStream::read(char* buffer, std::int64_t count) {
    if (count <= kMaxChunk) {
        while (true) {
            const ssize_t got = ::read(fd_, buffer, static_cast<std::size_t>(count));
            if (got == -1 && errno == EINTR) {
                continue;
            }
            return got;
        }
    }
    std::int64_t left = count;
    while (left > 0) {
        const std::int64_t chunk = std::min(left, kMaxChunk);
        const ssize_t got = ::read(fd_, buffer, static_cast<std::size_t>(chunk));
        if (got == -1) {
            if (errno == EINTR) {
                continue;
            }
            return got;
        }
        buffer += got;
        left -= got;
    }
    return count - left;
}

std::int64_t RawStream::write(const char* buffer, std::int64_t count) {
    std::int64_t left = count;
    while (left > 0) {
        const std::int64_t chunk = std::min(left, kMaxChunk);
        const ssize_t put = ::write(fd_, buffer, static_cast<std::size_t>(chunk));
        if (put == -1) {
            if (errno == EINTR) {
                continue;
            }
            return put;
        }
        buffer += put;
        left -= put;
    }
    return count - left;
}

Offset RawStream::seek(Offset offset, int whence) {
    while (true) {
        const off_t result = ::lseek(fd_, offset, whence);
        if (result == -1 && errno == EINTR) {
            continue;
        }
        return result;
    }
}

Offset RawStream::tell() {
    return RawStream::seek(0, SEEK_CUR);
}

Offset RawStream::size() {
    struct stat info{};
    int result = 0;
    do {
        result = ::fstat(fd_, &info);
    } while (result == -1 && errno == EINTR);
    if (result == -1) {
        return -1;
    }
    return S_ISREG(info.st_mode) ? info.st_size : 0;
}

int RawStream::truncate(Offset length) {
    int result = 0;
    do {
        result = ::ftruncate(fd_, length);
    } while (result == -1 && errno == EINTR);
    return result == -1 ? -1 : 0;
}

int RawStream::release() {
    if (released_) {
        return 0;
    }
    released_ = true;
    if (fd_ == -1) {
        return -1;
    }
    if (fd_ == STDIN_FILENO || fd_ == STDOUT_FILENO || fd_ == STDERR_FILENO) {
        return 0;
    }
    const int result = ::close(fd_);
    // The descriptor is gone even when close is interrupted.
    if (result == -1 && errno == EINTR) {
        errno = 0;
        return 0;
    }
    return result;
}

BufferedStream::BufferedStream(int fd, std::size_t buffer_size, Offset file_length, bool unbuffered)
    : RawStream(fd), buffer_(buffer_size), file_length_(file_length), unbuffered_(unbuffered) {}

int BufferedStream::write_back() {
    active_ = 0;
    if (ndirty_ == 0) {
        return 0;
    }
    if (physical_offset_ != buffer_offset_ && raw_seek(buffer_offset_, SEEK_SET) < 0) {
        return -1;
    }
    const std::int64_t written = RawStream::write(buffer_.data(), ndirty_);
    physical_offset_ = buffer_offset_ + written;
    file_length_ = std::max(file_length_, physical_offset_);
    ndirty_ -= written;
    return ndirty_ != 0 ? -1 : 0;
}

std::int64_t BufferedStream::read(char* buffer, std::int64_t count) {
    if (active_ == 0) {
        buffer_offset_ = logical_offset_;
    }
    const auto size = static_cast<std::int64_t>(buffer_.size());
    if (logical_offset_ + count <= buffer_offset_ + active_ && buffer_offset_ <= logical_offset_) {
        if (count != 0) {
            std::memcpy(buffer, buffer_.data() + (logical_offset_ - buffer_offset_),
                        static_cast<std::size_t>(count));
        }
    } else {
        // Copy the active bytes first, then read the rest directly or
        // through the buffer.
        char* p = buffer;
        std::int64_t nread = 0;
        if (logical_offset_ >= buffer_offset_ && buffer_offset_ + active_ >= logical_offset_) {
            nread = active_ - (logical_offset_ - buffer_offset_);
            std::memcpy(buffer, buffer_.data() + (logical_offset_ - buffer_offset_),
                        static_cast<std::size_t>(nread));
            p += nread;
        }
        const std::int64_t to_read = count - nread;
        const Offset new_logical = logical_offset_ + nread;
        if (physical_offset_ != new_logical && raw_seek(new_logical, SEEK_SET) < 0) {
            return -1;
        }
        buffer_offset_ = physical_offset_ = new_logical;
        std::int64_t did_read = 0;
        if (to_read <= size / 2) {
            did_read = RawStream::read(buffer_.data(), size);
            if (did_read < 0) {
                return did_read;
            }
            physical_offset_ += did_read;
            active_ = did_read;
            did_read = std::min(did_read, to_read);
            std::memcpy(p, buffer_.data(), static_cast<std::size_t>(did_read));
        } else {
            did_read = RawStream::read(p, to_read);
            if (did_read < 0) {
                return did_read;
            }
            physical_offset_ += did_read;
            active_ = 0;
        }
        count = did_read + nread;
    }
    logical_offset_ += count;
    return count;
}

std::int64_t BufferedStream::write(const char* buffer, std::int64_t count) {
    if (count == 0) {
        return 0;
    }
    if (ndirty_ == 0) {
        buffer_offset_ = logical_offset_;
    }
    const auto size = static_cast<std::int64_t>(buffer_.size());
    // Large writes to an empty buffer go straight to the file, so that the
    // buffer is not flushed at every write.
    if (!(ndirty_ == 0 && count > size / 2) && logical_offset_ + count <= buffer_offset_ + size &&
        buffer_offset_ <= logical_offset_ && buffer_offset_ + ndirty_ >= logical_offset_) {
        std::memcpy(buffer_.data() + (logical_offset_ - buffer_offset_), buffer,
                    static_cast<std::size_t>(count));
        ndirty_ = std::max(ndirty_, (logical_offset_ - buffer_offset_) + count);
    } else {
        (void)write_back();
        if (count <= size / 2) {
            std::memcpy(buffer_.data(), buffer, static_cast<std::size_t>(count));
            buffer_offset_ = logical_offset_;
            ndirty_ += count;
        } else {
            if (physical_offset_ != logical_offset_) {
                if (raw_seek(logical_offset_, SEEK_SET) < 0) {
                    return -1;
                }
                physical_offset_ = logical_offset_;
            }
            count = RawStream::write(buffer, count);
            physical_offset_ += count;
        }
    }
    logical_offset_ += count;
    file_length_ = std::max(file_length_, logical_offset_);
    return count;
}

int BufferedStream::markeor() {
    if (unbuffered_ || ndirty_ >= static_cast<std::int64_t>(buffer_.size()) / 2) {
        return write_back();
    }
    return 0;
}

Offset BufferedStream::seek(Offset offset, int whence) {
    switch (whence) {
        case SEEK_SET:
            break;
        case SEEK_CUR:
            offset += logical_offset_;
            break;
        case SEEK_END:
            offset += file_length_;
            break;
        default:
            return -1;
    }
    if (offset < 0) {
        errno = EINVAL;
        return -1;
    }
    logical_offset_ = offset;
    return offset;
}

int BufferedStream::truncate(Offset length) {
    if (write_back() != 0) {
        return -1;
    }
    const int result = RawStream::truncate(length);
    if (result == 0) {
        file_length_ = length;
    }
    return result;
}

int BufferedStream::close() {
    if (write_back() != 0) {
        (void)release();
        return -1;
    }
    return release();
}

MemoryStream::MemoryStream(char* base, std::size_t length)
    : read_base_(base), write_base_(base), file_length_(static_cast<Offset>(length)) {}

MemoryStream::MemoryStream(const char* base, std::size_t length)
    : read_base_(base), write_base_(nullptr), file_length_(static_cast<Offset>(length)) {}

const char* MemoryStream::alloc_r(std::size_t* length) {
    const Offset where = logical_offset_;
    if (where < 0 || where > file_length_) {
        return nullptr;
    }
    const Offset n = file_length_ - where;
    if (static_cast<Offset>(*length) > n) {
        *length = static_cast<std::size_t>(n);
    }
    logical_offset_ = where + static_cast<Offset>(*length);
    return read_base_ + where;
}

char* MemoryStream::alloc_w(std::size_t length) {
    const Offset where = logical_offset_;
    const Offset end = where + static_cast<Offset>(length);
    if (where < 0 || end > file_length_ || write_base_ == nullptr) {
        return nullptr;
    }
    logical_offset_ = end;
    return write_base_ + where;
}

std::int64_t MemoryStream::read(char* buffer, std::int64_t count) {
    auto length = static_cast<std::size_t>(count);
    const char* p = alloc_r(&length);
    if (p == nullptr) {
        return 0;
    }
    std::memcpy(buffer, p, length);
    return static_cast<std::int64_t>(length);
}

std::int64_t MemoryStream::write(const char* buffer, std::int64_t count) {
    char* p = alloc_w(static_cast<std::size_t>(count));
    if (p == nullptr) {
        return 0;
    }
    std::memcpy(p, buffer, static_cast<std::size_t>(count));
    return count;
}

Offset MemoryStream::seek(Offset offset, int whence) {
    switch (whence) {
        case SEEK_SET:
            break;
        case SEEK_CUR:
            offset += logical_offset_;
            break;
        case SEEK_END:
            offset += file_length_;
            break;
        default:
            return -1;
    }
    if (offset > file_length_) {
        errno = EINVAL;
        return -1;
    }
    logical_offset_ = offset;
    return offset >= 0 ? offset : 0;
}

std::unique_ptr<Stream> fd_to_stream(int fd, bool unformatted) {
    struct stat info{};
    int result = 0;
    do {
        result = ::fstat(fd, &info);
    } while (result == -1 && errno == EINTR);
    if (result == -1) {
        return std::make_unique<RawStream>(errno == EBADF ? -1 : fd);
    }
    if (S_ISREG(info.st_mode)) {
        return std::make_unique<BufferedStream>(
            fd, unformatted ? kUnformattedBufferSize : kFormattedBufferSize, info.st_size, false);
    }
    if (unformatted) {
        return std::make_unique<BufferedStream>(fd, kUnformattedBufferSize, info.st_size, true);
    }
    return std::make_unique<RawStream>(fd);
}

}  // namespace barracuda::fortran::detail
