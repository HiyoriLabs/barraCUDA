#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The ring through which the diagnostic image's serial mode
// (cuda_backend.hpp) hands the host what its device code writes, traces and
// reports (fortran/device_records.hpp). The device appends records to the
// ring, in mapped pinned host memory, waiting while it is full; the host
// drains it into a buffer while the sweep runs, and replays the records in
// order once the sweep's module state is back on the host: writes through
// its Io, traces through STRACE with the host's count of the routine's
// entries, errors through MSGERR, and SANDL's warning of a Courant number
// over 10 through swan::sandl_courant_warning.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::backend::cuda {

// A record's header, followed by length bytes, and padding to a multiple of
// 8 bytes.
struct RecordHeader {
    std::uint32_t kind = 0;
    std::uint32_t length = 0;
};

enum class RecordKind : std::uint32_t {
    kWrite,  // a WriteRecord, then the format
    kInt,
    kFloat,
    kDouble,
    kBool,  // a byte
    kInt8,
    kText,
    kEnd,
    kTrace,  // the routine's name
    kMessage,  // the level, an int32, then the text
    kCourant,  // SANDL's warning of a Courant number over 10
};

struct WriteRecord {
    std::int32_t unit = 0;
    std::int32_t rec = 0;
    std::uint8_t end = 0;
    std::uint8_t eor = 0;
    std::uint8_t error = 0;
    std::uint8_t pad = 0;
};

// The ring as the device sees it: its counters and records, in mapped host
// memory, and how many bytes the device has appended and knows drained.
struct RingView {
    std::uint64_t* head = nullptr;  // bytes appended, which the device advances
    std::uint64_t* tail = nullptr;  // bytes drained, which the host advances
    unsigned char* data = nullptr;
    std::uint64_t capacity = 0;
    std::uint64_t appended = 0;
    std::uint64_t drained = 0;
};

// The bytes a record of length bytes takes.
constexpr std::uint64_t record_size(std::uint64_t length) {
    return (sizeof(RecordHeader) + length + 7) / 8 * 8;
}

// The host's side of a ring of capacity bytes.
class Ring {
public:
    explicit Ring(std::size_t capacity);
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    Ring(Ring&&) = delete;
    Ring& operator=(Ring&&) = delete;
    ~Ring();

    // The ring, empty, for the device.
    [[nodiscard]] RingView view();
    // Appends the records the device has appended since to records.
    void drain(std::vector<unsigned char>& records);
    // Drains the ring into records until the device has run the launches so
    // far, polling rather than waiting, so as to drain it while the device
    // fills it, but sleeping between polls, so as not to hold a core. Whether
    // they ran to their end: the ring lives in host memory, so it drains
    // after a stop too, and the records hold what the stopped launch wrote.
    bool drain_until_done(std::vector<unsigned char>& records);

private:
    // head, tail, then the records.
    unsigned char* host_ = nullptr;
    unsigned char* device_ = nullptr;
    std::size_t capacity_ = 0;
};

// Replays records, as the host would have made those calls, with the module
// state m.
void replay(std::span<const unsigned char> records, model::Modules& m, fortran::Io& io);

}  // namespace barracuda::backend::cuda
