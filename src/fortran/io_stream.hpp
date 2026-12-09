#pragma once

// The byte streams under the units, after libgfortran's io/unix.c: raw and
// buffered access to a file descriptor, and an internal file in memory.
// Each method keeps the C return conventions: a negative value is an error
// with errno set.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace barracuda::fortran::detail {

using Offset = std::int64_t;

class Stream {
public:
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream(Stream&&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream& operator=(Stream&&) = delete;
    virtual ~Stream() = default;

    virtual std::int64_t read(char* buffer, std::int64_t count) = 0;
    virtual std::int64_t write(const char* buffer, std::int64_t count) = 0;
    virtual Offset seek(Offset offset, int whence) = 0;
    virtual Offset tell() = 0;
    virtual Offset size() = 0;
    virtual int truncate(Offset length) = 0;
    virtual int flush() = 0;
    // The end of a record: buffered streams may write out their buffer.
    virtual int markeor() = 0;
    // sclose: flushes and releases the descriptor. Nothing else may follow.
    virtual int close() = 0;
    // The descriptor, or -1 for an internal file.
    [[nodiscard]] virtual int fd() const { return -1; }
};

// raw_*: every call goes to the descriptor. Standard input, output and
// error are never closed.
class RawStream : public Stream {
public:
    explicit RawStream(int fd) : fd_(fd) {}
    RawStream(const RawStream&) = delete;
    RawStream(RawStream&&) = delete;
    RawStream& operator=(const RawStream&) = delete;
    RawStream& operator=(RawStream&&) = delete;
    ~RawStream() override { release(); }

    std::int64_t read(char* buffer, std::int64_t count) override;
    std::int64_t write(const char* buffer, std::int64_t count) override;
    Offset seek(Offset offset, int whence) override;
    Offset tell() override;
    Offset size() override;
    int truncate(Offset length) override;
    int flush() override { return 0; }
    int markeor() override { return 0; }
    int close() override { return release(); }
    [[nodiscard]] int fd() const override { return fd_; }

protected:
    int release();
    [[nodiscard]] bool released() const { return released_; }

private:
    int fd_;
    bool released_ = false;
};

// buf_*: a write-back buffer over the descriptor, tracking the logical
// offset and the file length itself. unbuffered streams write out their
// buffer at the end of every record.
class BufferedStream : public RawStream {
public:
    BufferedStream(int fd, std::size_t buffer_size, Offset file_length, bool unbuffered);
    BufferedStream(const BufferedStream&) = delete;
    BufferedStream(BufferedStream&&) = delete;
    BufferedStream& operator=(const BufferedStream&) = delete;
    BufferedStream& operator=(BufferedStream&&) = delete;
    ~BufferedStream() override {
        if (!released()) {
            (void)write_back();
        }
    }

    std::int64_t read(char* buffer, std::int64_t count) override;
    std::int64_t write(const char* buffer, std::int64_t count) override;
    Offset seek(Offset offset, int whence) override;
    Offset tell() override { return seek(0, SEEK_CUR); }
    Offset size() override { return file_length_; }
    int truncate(Offset length) override;
    int flush() override { return write_back(); }
    int markeor() override;
    int close() override;

private:
    int write_back();
    Offset raw_seek(Offset offset, int whence) { return RawStream::seek(offset, whence); }

    std::vector<char> buffer_;
    Offset buffer_offset_ = 0;
    Offset physical_offset_ = 0;
    Offset logical_offset_ = 0;
    Offset file_length_;
    std::int64_t active_ = 0;
    std::int64_t ndirty_ = 0;
    bool unbuffered_;
};

// mem_*: an internal file. A read-only one comes from an internal READ.
class MemoryStream : public Stream {
public:
    MemoryStream(char* base, std::size_t length);
    MemoryStream(const char* base, std::size_t length);

    // mem_alloc_r and mem_alloc_w: the bytes at the current position, or
    // null outside the file; length is clipped for reading.
    const char* alloc_r(std::size_t* length);
    char* alloc_w(std::size_t length);

    std::int64_t read(char* buffer, std::int64_t count) override;
    std::int64_t write(const char* buffer, std::int64_t count) override;
    Offset seek(Offset offset, int whence) override;
    Offset tell() override { return logical_offset_; }
    Offset size() override { return file_length_; }
    int truncate(Offset /*length*/) override { return 0; }
    int flush() override { return 0; }
    int markeor() override { return 0; }
    int close() override { return 0; }

private:
    const char* read_base_;
    char* write_base_;
    Offset logical_offset_ = 0;
    Offset file_length_;
};

// fd_to_stream: buffered for regular files, raw otherwise, except that
// unformatted access is always buffered.
std::unique_ptr<Stream> fd_to_stream(int fd, bool unformatted);

}  // namespace barracuda::fortran::detail
