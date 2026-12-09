#pragma once

// The record buffer of a formatted unit, after libgfortran's io/fbuf.c. A
// record is built here and written to the stream when it ends, so that tab
// edit descriptors can move back and forth within it.

#include <cstddef>
#include <vector>

#include "fortran/io_flags.hpp"
#include "fortran/io_stream.hpp"

namespace barracuda::fortran::detail {

class FormatBuffer {
public:
    // fbuf_init: a length of 0 means 512 bytes.
    explicit FormatBuffer(std::size_t length);

    // fbuf_reset: flushes and empties the buffer. Returns how far the
    // stream must move back over bytes read ahead.
    std::ptrdiff_t reset(Stream& stream, Mode mode);
    // fbuf_alloc: length bytes at the current position, growing the buffer.
    char* alloc(std::size_t length);
    // fbuf_flush: writes the bytes before the position when writing, and
    // keeps those after it. Returns -1 on failure.
    int flush(Stream& stream, Mode mode);
    // fbuf_flush_list: the same for list-directed transfer, once the buffer
    // holds at least 512 kB.
    int flush_list(Stream& stream, Mode mode);
    // fbuf_seek: -1 outside the bytes in the buffer.
    std::ptrdiff_t seek(std::ptrdiff_t offset, int whence);
    // fbuf_read: at least *length bytes from the position, reading the
    // stream as needed; *length is shortened at end of file. Null on error.
    char* read(Stream& stream, std::size_t* length);
    // fbuf_getc: the next byte, or EOF.
    int getc(Stream& stream);

    [[nodiscard]] std::size_t pos() const { return pos_; }
    [[nodiscard]] std::size_t act() const { return act_; }
    // fbuf_getptr: the byte at the position.
    [[nodiscard]] const char* getptr() const { return buf_.data() + pos_; }

private:
    std::vector<char> buf_;
    std::size_t pos_ = 0;
    std::size_t act_ = 0;
};

}  // namespace barracuda::fortran::detail
