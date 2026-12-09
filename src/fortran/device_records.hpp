#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// In the CUDA backend's diagnostic device image (backend/cuda/cuda_backend.hpp),
// the device code that writes, traces or reports an error appends a record
// of it to a ring, which the backend replays on the host, in order, through
// its Io, STRACE and MSGERR (backend/cuda/ring.hpp). Only the image's serial
// mode, which runs a sweep's points one at a time in SWAN's order, attaches
// a ring; elsewhere a record stops the device, as a write does in the normal
// image. Texts are C strings or have their lengths: device code never makes a
// std::string_view of a C string (io.hpp).

#if defined(__CUDACC__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)

#include <cstddef>
#include <cstdint>

namespace barracuda::fortran {

namespace detail {
class TransferState;
}  // namespace detail

namespace records {

// The length of the C string text.
__device__ inline std::size_t length(const char* text) {
    std::size_t n = 0;
    while (text[n] != '\0') {
        ++n;
    }
    return n;
}

// A WRITE statement's start, with the specifiers Io::write takes, and the
// state of its Transfer, which marks the statement as recorded.
__device__ detail::TransferState* write(int unit, const char* format, std::size_t format_length,
                                        bool end, bool eor, bool error, int rec);
// The statement's output list items, and its end.
__device__ void item(int value);
__device__ void item(float value);
__device__ void item(double value);
__device__ void item(bool value);
__device__ void item(std::int8_t value);
__device__ void item(const char* text, std::size_t text_length);
__device__ void end();

// STRACE's call for routine routine, and MSGERR's call with level and text.
__device__ void trace(const char* routine);
__device__ void message(int level, const char* text);

// SANDL's warning of a Courant number over 10, where SWAN gives it among the
// sweep's writes, if a ring is attached; false, recording nothing, if not.
__device__ bool courant();

}  // namespace records

}  // namespace barracuda::fortran

#endif
