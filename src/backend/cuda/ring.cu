// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/ring.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#include "command/ocpmix.hpp"
#include "fortran/device_records.hpp"
#include "grid/svalqi.hpp"
#include "grid/swancrossobstacle.hpp"
#include "grid/tcross.hpp"
#include "kinematics/kscip1.hpp"
#include "numerics/sandl.hpp"
#include "service/degcnv.hpp"
#include "service/gammaf.hpp"

namespace barracuda::backend::cuda {

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ring: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

// The ring's counters, before its records.
constexpr std::size_t kCounters = 2 * sizeof(std::uint64_t);

// The host's count of STRACE's entries of routine, for the device's calls:
// the host's own for the routines that host code calls too, and otherwise a
// count of the device's that lasts the process, as SWAN's SAVE does.
int& entries(const std::string& routine) {
    if (routine == "KSCIP1") {
        return swan::detail::kscip1_entries();
    }
    if (routine == "EQREAL") {
        return swan::detail::eqreal_entries();
    }
    if (routine == "TCROSS") {
        return swan::detail::tcross_entries();
    }
    if (routine == "SwanCrossObstacle") {
        return swan::detail::swancrossobstacle_entries();
    }
    if (routine == "DEGCNV") {
        return swan::detail::degcnv_entries();
    }
    if (routine == "GAMMAF") {
        return swan::detail::gammaf_entries();
    }
    if (routine == "SVALQI") {
        return swan::detail::svalqi_entries();
    }
    if (routine == "STPNOW") {
        return swan::detail::stpnow_entries();
    }
    static std::map<std::string, int> device_routines;
    return device_routines[routine];
}

template <typename T>
T read(const unsigned char* bytes) {
    T value{};
    std::memcpy(&value, bytes, sizeof value);
    return value;
}

}  // namespace

Ring::Ring(std::size_t capacity) : capacity_(capacity) {
    void* host = nullptr;
    check(cudaHostAlloc(&host, kCounters + capacity, cudaHostAllocMapped), "cudaHostAlloc");
    host_ = static_cast<unsigned char*>(host);
    void* device = nullptr;
    check(cudaHostGetDevicePointer(&device, host, 0), "cudaHostGetDevicePointer");
    device_ = static_cast<unsigned char*>(device);
}

Ring::~Ring() {
    (void)cudaFreeHost(host_);
}

RingView Ring::view() {
    std::memset(host_, 0, kCounters);
    return {.head = reinterpret_cast<std::uint64_t*>(device_),
            .tail = reinterpret_cast<std::uint64_t*>(device_ + sizeof(std::uint64_t)),
            .data = device_ + kCounters,
            .capacity = capacity_};
}

void Ring::drain(std::vector<unsigned char>& records) {
    auto& head = *reinterpret_cast<std::uint64_t*>(host_);
    auto& tail = *reinterpret_cast<std::uint64_t*>(host_ + sizeof(std::uint64_t));
    const std::uint64_t appended =
        std::atomic_ref<std::uint64_t>(head).load(std::memory_order_acquire);
    std::uint64_t drained = std::atomic_ref<std::uint64_t>(tail).load(std::memory_order_relaxed);
    for (; drained < appended; ++drained) {
        records.push_back(host_[kCounters + drained % capacity_]);
    }
    std::atomic_ref<std::uint64_t>(tail).store(drained, std::memory_order_release);
}

bool Ring::drain_until_done(std::vector<unsigned char>& records) {
    while (cudaStreamQuery(nullptr) == cudaErrorNotReady) {
        drain(records);
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    drain(records);
    return cudaStreamQuery(nullptr) == cudaSuccess;
}

void replay(std::span<const unsigned char> records, model::Modules& m, fortran::Io& io) {
    std::optional<fortran::Transfer> statement;
    std::size_t at = 0;
    while (at < records.size()) {
        const auto header = read<RecordHeader>(records.data() + at);
        const unsigned char* bytes = records.data() + at + sizeof header;
        const auto text = [&](std::size_t from) {
            return std::string_view(reinterpret_cast<const char*>(bytes + from),
                                    header.length - from);
        };
        switch (static_cast<RecordKind>(header.kind)) {
            case RecordKind::kWrite: {
                const auto w = read<WriteRecord>(bytes);
                statement.emplace(
                    io.write(w.unit, text(sizeof w),
                             {.end = w.end != 0, .eor = w.eor != 0, .error = w.error != 0}, w.rec));
                break;
            }
            case RecordKind::kInt:
                *statement << read<int>(bytes);
                break;
            case RecordKind::kFloat:
                *statement << read<float>(bytes);
                break;
            case RecordKind::kDouble:
                *statement << read<double>(bytes);
                break;
            case RecordKind::kBool:
                *statement << (read<std::uint8_t>(bytes) != 0);
                break;
            case RecordKind::kInt8:
                *statement << read<std::int8_t>(bytes);
                break;
            case RecordKind::kText:
                *statement << text(0);
                break;
            case RecordKind::kEnd:
                statement.reset();
                break;
            case RecordKind::kTrace: {
                const std::string routine(text(0));
                swan::strace(m, io, entries(routine), routine.c_str());
                break;
            }
            case RecordKind::kMessage:
                swan::msgerr(m, io, read<std::int32_t>(bytes), text(sizeof(std::int32_t)));
                break;
            case RecordKind::kCourant:
                swan::sandl_courant_warning(m, io);
                break;
        }
        at += record_size(header.length);
    }
}

}  // namespace barracuda::backend::cuda

#ifdef BARRACUDA_DEVICE_DIAGNOSTICS

namespace barracuda::backend::cuda {

namespace {

// The ring that the serial mode attaches, through barracuda_set_ring.
__device__ RingView g_ring;

__device__ void put(const RingView& r, std::uint64_t at, const void* bytes, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(bytes);
    for (std::size_t i = 0; i < n; ++i) {
        r.data[(at + i) % r.capacity] = b[i];
    }
}

// Appends a record of kind with the payload a then b, once the host has
// drained room for it. Out of line, as are the records' functions below:
// inlined at every write of the sweep, they would swell the image's kernel.
__device__ __noinline__ void append(RecordKind kind, const void* a, std::size_t na,
                                    const void* b = nullptr, std::size_t nb = 0) {
    RingView& r = g_ring;
    const std::uint64_t length = na + nb;
    const std::uint64_t size = record_size(length);
    if (r.data == nullptr || size > r.capacity) {
        __trap();
    }
    while (r.appended + size - r.drained > r.capacity) {
        r.drained = *static_cast<volatile std::uint64_t*>(r.tail);
    }
    const RecordHeader header{.kind = static_cast<std::uint32_t>(kind),
                              .length = static_cast<std::uint32_t>(length)};
    put(r, r.appended, &header, sizeof header);
    put(r, r.appended + sizeof header, a, na);
    put(r, r.appended + sizeof header + na, b, nb);
    r.appended += size;
    __threadfence_system();
    *static_cast<volatile std::uint64_t*>(r.head) = r.appended;
}

}  // namespace

}  // namespace barracuda::backend::cuda

namespace barracuda::fortran::records {

using backend::cuda::append;
using backend::cuda::RecordKind;

__device__ __noinline__ detail::TransferState* write(int unit, const char* format,
                                                     std::size_t format_length, bool end, bool eor,
                                                     bool error, int rec) {
    const backend::cuda::WriteRecord w{.unit = unit,
                                       .rec = rec,
                                       .end = static_cast<std::uint8_t>(end),
                                       .eor = static_cast<std::uint8_t>(eor),
                                       .error = static_cast<std::uint8_t>(error)};
    append(RecordKind::kWrite, &w, sizeof w, format, format_length);
    // Any pointer but null marks the Transfer as one to end with a record.
    return reinterpret_cast<detail::TransferState*>(&backend::cuda::g_ring);
}

__device__ __noinline__ void item(int value) {
    append(RecordKind::kInt, &value, sizeof value);
}
__device__ __noinline__ void item(float value) {
    append(RecordKind::kFloat, &value, sizeof value);
}
__device__ __noinline__ void item(double value) {
    append(RecordKind::kDouble, &value, sizeof value);
}
__device__ __noinline__ void item(bool value) {
    const auto byte = static_cast<std::uint8_t>(value);
    append(RecordKind::kBool, &byte, sizeof byte);
}
__device__ __noinline__ void item(std::int8_t value) {
    append(RecordKind::kInt8, &value, sizeof value);
}
__device__ __noinline__ void item(const char* text, std::size_t text_length) {
    append(RecordKind::kText, text, text_length);
}
__device__ __noinline__ void end() {
    append(RecordKind::kEnd, nullptr, 0);
}
__device__ __noinline__ void trace(const char* routine) {
    append(RecordKind::kTrace, routine, length(routine));
}
__device__ __noinline__ void message(int level, const char* text) {
    const std::int32_t l = level;
    append(RecordKind::kMessage, &l, sizeof l, text, length(text));
}
__device__ __noinline__ bool courant() {
    if (backend::cuda::g_ring.data == nullptr) {
        return false;
    }
    append(RecordKind::kCourant, nullptr, 0);
    return true;
}

}  // namespace barracuda::fortran::records

// Attaches ring to the diagnostic image's device code, or detaches it.
extern "C" __global__ void barracuda_set_ring(barracuda::backend::cuda::RingView ring) {
    barracuda::backend::cuda::g_ring = ring;
}

#endif
