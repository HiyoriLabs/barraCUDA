// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLMAT, the solve of each frequency's tridiagonal system at a point
// (solver/solmat.hpp), on a device against the host, as the diagnostic image
// runs it (solmat_with_aliases). A warp's lanes solve the frequencies at
// once, but where a frequency with no direction in the sweep starts its back
// substitution in the previous frequency's bins, with 3, 4 or 6 to 9
// directions, lane 0 solves them in SWAN's order. AC2, IMATRA and IMATDA must
// come out with the same bits, with more frequencies than lanes. Where the
// first frequency has no direction, SWAN's back substitution starts before the
// arrays: a device stops there, in the diagnostic image after one message to
// its ring, which a device image of the test's own attaches. The normal image's
// solmat, which leaves all that out, must match the host where no frequency
// starts in another's bins.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backend/cuda/ring.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "solver/solmat.hpp"

// SOLMAT and the ring, as the diagnostic image compiles them, in a device
// image of the test's own (tests/CMakeLists.txt, gpu/solmat_ring_image.cu).
extern "C" const unsigned char barracuda_solmat_ring_image[];

namespace barracuda {
namespace {

// The elements before each array on the device, zero: a read before the
// array, as SWAN's at the first frequency would be, reads them rather than
// memory outside the allocation.
constexpr std::size_t kPadding = 16;

// n elements on the device, a copy of host's, after kPadding of padding;
// whether they got there.
template <typename T>
class Device {
public:
    explicit Device(const std::vector<T>& host) : n_(host.size()) {
        std::vector<T> padded(kPadding);
        padded.insert(padded.end(), host.begin(), host.end());
        ok_ = cudaMalloc(&data_, padded.size() * sizeof(T)) == cudaSuccess &&
              cudaMemcpy(data_, padded.data(), padded.size() * sizeof(T), cudaMemcpyHostToDevice) ==
                  cudaSuccess;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
    ~Device() { (void)cudaFree(data_); }

    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] T* get() const { return data_ + kPadding; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(n_);
        EXPECT_EQ(cudaMemcpy(host.data(), data_ + kPadding, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t n_;
    bool ok_ = false;
};

__global__ void run_solmat(bool aliases, model::Sweep* m, fortran::Io* io, const int* idcmin,
                           const int* idcmax, float* ac2, float* imatra, float* imatda,
                           const float* imatua, const float* imatla) {
    if (aliases) {
        swan::solmat_with_aliases(*m, *io, idcmin, idcmax, ac2, imatra, imatda, imatua, imatla);
    } else {
        swan::solmat(*m, *io, idcmin, idcmax, ac2, imatra, imatda, imatua, imatla);
    }
}

// A point's systems: point 2 of 3, the directions of each frequency in the
// sweep, and SOLMAT's arrays.
struct Systems {
    int mdc = 0;
    int msc = 0;
    std::vector<int> idcmin;
    std::vector<int> idcmax;
    std::vector<float> ac2;
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> imatua;
    std::vector<float> imatla;
};

// The ranges SWPSEL gives, by kind: the whole circle, none (IDCMIN 9, IDCMAX
// -9), directions MDC and 1, wrapped below 1, and directions 1 to MDC - 1.
// The first frequency is never empty here.
Systems systems(int mdc, int msc, bool empty, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    Systems s;
    s.mdc = mdc;
    s.msc = msc;
    for (int is = 1; is <= msc; ++is) {
        int kind = (is + static_cast<int>(seed)) % 4;
        if (kind == 1 && (!empty || is == 1)) {
            kind = 0;
        }
        const std::pair<int, int> range = kind == 0   ? std::pair{1, mdc}
                                          : kind == 1 ? std::pair{9, -9}
                                          : kind == 2 ? std::pair{0, 1}
                                                      : std::pair{1, mdc - 1};
        s.idcmin.push_back(range.first);
        s.idcmax.push_back(range.second);
    }
    const auto bins = static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc);
    for (std::size_t i = 0; i < 3 * bins; ++i) {
        s.ac2.push_back(unit(rng));
    }
    for (std::size_t i = 0; i < bins; ++i) {
        s.imatda.push_back(1.F + (2.F * unit(rng)));
        s.imatla.push_back(-unit(rng));
        s.imatua.push_back(-unit(rng));
        s.imatra.push_back(unit(rng) - 0.2F);
    }
    return s;
}

std::unique_ptr<model::Modules> state(const Systems& s) {
    auto m = std::make_unique<model::Modules>();
    m->swcomm3.mdc = s.mdc;
    m->swcomm3.msc = s.msc;
    m->swcomm3.mcgrd = 3;
    m->swcomm3.kcgrd(1) = 2;
    return m;
}

Systems on_host(Systems s) {
    const auto m = state(s);
    fortran::Io io;
    swan::solmat(*m, io, s.idcmin.data(), s.idcmax.data(), s.ac2.data(), s.imatra.data(),
                 s.imatda.data(), s.imatua.data(), s.imatla.data());
    return s;
}

// How SOLMAT ran on a device: whether its state and arrays got there, and
// how the launch ended.
struct DeviceRun {
    bool set_up = false;
    cudaError_t status = cudaErrorNotReady;
};

// SOLMAT on a device, which launch starts on its state and arrays there,
// returning how the start went; where it completed, s holds its results.
template <typename Launch>
DeviceRun run_on_device(Systems& s, Launch&& launch) {
    const auto m = state(s);
    auto sweep = std::make_unique<model::Sweep>();
    model::load(*sweep, *m);
    sweep->host = nullptr;
    DeviceRun run;
    model::Sweep* d_sweep = nullptr;
    const bool sweep_set_up = cudaMalloc(&d_sweep, sizeof(model::Sweep)) == cudaSuccess &&
                              cudaMemcpy(d_sweep, sweep.get(), sizeof(model::Sweep),
                                         cudaMemcpyHostToDevice) == cudaSuccess;
    const Device<int> idcmin(s.idcmin), idcmax(s.idcmax);
    const Device<float> ac2(s.ac2), imatra(s.imatra), imatda(s.imatda), imatua(s.imatua),
        imatla(s.imatla);
    run.set_up = sweep_set_up && idcmin.ok() && idcmax.ok() && ac2.ok() && imatra.ok() &&
                 imatda.ok() && imatua.ok() && imatla.ok();
    if (!run.set_up) {
        (void)cudaFree(d_sweep);
        return run;
    }
    fortran::Io io;
    run.status = launch(d_sweep, &io, idcmin.get(), idcmax.get(), ac2.get(), imatra.get(),
                        imatda.get(), imatua.get(), imatla.get());
    if (run.status == cudaSuccess) {
        run.status = cudaDeviceSynchronize();
    }
    if (run.status == cudaSuccess) {
        s.ac2 = ac2.download();
        s.imatra = imatra.download();
        s.imatda = imatda.download();
        (void)cudaFree(d_sweep);
    }
    return run;
}

// SOLMAT on a warp of 32 lanes, with solmat_alias where aliases; where it
// completed, s holds its results.
DeviceRun on_device(Systems& s, bool aliases) {
    return run_on_device(s, [aliases](model::Sweep* m, fortran::Io* io, const int* idcmin,
                                      const int* idcmax, float* ac2, float* imatra, float* imatda,
                                      const float* imatua, const float* imatla) {
        run_solmat<<<1, 32>>>(aliases, m, io, idcmin, idcmax, ac2, imatra, imatda, imatua, imatla);
        return cudaGetLastError();
    });
}

// How SOLMAT ran in the ring image, and the records its ring took.
struct RingRun {
    DeviceRun run;
    std::vector<unsigned char> records;
};

// SOLMAT in the ring image on threads lanes, a warp as the diagnostic image
// runs a point or the one thread of its serial mode, with a ring attached as
// that mode attaches it.
RingRun in_ring_image(Systems& s, unsigned int threads) {
    RingRun r;
    cudaLibrary_t library = nullptr;
    cudaKernel_t set_ring = nullptr;
    cudaKernel_t kernel = nullptr;
    if (cudaLibraryLoadData(&library, barracuda_solmat_ring_image, nullptr, nullptr, 0, nullptr,
                            nullptr, 0) != cudaSuccess ||
        cudaLibraryGetKernel(&set_ring, library, "barracuda_set_ring") != cudaSuccess ||
        cudaLibraryGetKernel(&kernel, library, "barracuda_test_solmat") != cudaSuccess) {
        return r;
    }
    backend::cuda::Ring ring(std::size_t{1} << 16);
    backend::cuda::RingView view = ring.view();
    std::array<void*, 1> attach{&view};
    if (cudaLaunchKernel(reinterpret_cast<const void*>(set_ring), dim3(1), dim3(1), attach.data(),
                         0, nullptr) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        return r;
    }
    r.run = run_on_device(
        s, [&](model::Sweep* m, fortran::Io* io, const int* idcmin, const int* idcmax, float* ac2,
               float* imatra, float* imatda, const float* imatua, const float* imatla) {
            std::array<void*, 9> args{&m,      &io,     &idcmin, &idcmax, &ac2,
                                      &imatra, &imatda, &imatua, &imatla};
            return cudaLaunchKernel(reinterpret_cast<const void*>(kernel), dim3(1), dim3(threads),
                                    args.data(), 0, nullptr);
        });
    ring.drain(r.records);
    (void)cudaLibraryUnload(library);
    return r;
}

// The records, as text: how many, and each message's level and text, or
// another record's kind.
std::string described(const std::vector<unsigned char>& records) {
    std::string text;
    int count = 0;
    std::size_t at = 0;
    while (at + sizeof(backend::cuda::RecordHeader) <= records.size()) {
        backend::cuda::RecordHeader header;
        std::memcpy(&header, records.data() + at, sizeof header);
        const std::size_t payload = at + sizeof header;
        ++count;
        if (header.kind == static_cast<std::uint32_t>(backend::cuda::RecordKind::kMessage) &&
            header.length >= sizeof(std::int32_t) && payload + header.length <= records.size()) {
            std::int32_t level = 0;
            std::memcpy(&level, records.data() + payload, sizeof level);
            text +=
                "; message " + std::to_string(level) + ": " +
                std::string(reinterpret_cast<const char*>(records.data()) + payload + sizeof level,
                            header.length - sizeof level);
        } else {
            text += "; a record of kind " + std::to_string(header.kind);
        }
        at += backend::cuda::record_size(header.length);
    }
    return "records: " + std::to_string(count) + text;
}

// Where a's elements first differ from b's, bit for bit, or nothing.
std::string difference(const char* name, const std::vector<float>& a, const std::vector<float>& b) {
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            return std::string(name) + "[" + std::to_string(i) + "]: device " +
                   std::to_string(a[i]) + ", host " + std::to_string(b[i]);
        }
    }
    return a.size() == b.size() ? "" : std::string(name) + ": sizes differ";
}

// With 3, 8 and 9 directions and empty frequencies, which start at the
// previous frequency's bins; with 8 and none; and with 5 and 12, whose empty
// frequencies start at a bin of their own, solved at once, by the normal
// image's solmat too.
TEST(DeviceSolmat, MatchesHost) {
    struct Case {
        int mdc;
        bool empty;
        bool alias;
    };
    for (const Case c : {Case{8, true, true}, Case{3, true, true}, Case{9, true, true},
                         Case{8, false, false}, Case{5, true, false}, Case{12, true, false}}) {
        const Systems in = systems(c.mdc, 40, c.empty, 4241U + static_cast<std::uint32_t>(c.mdc));
        const Systems host = on_host(in);
        for (const bool aliases : {true, false}) {
            if (c.alias && !aliases) {
                continue;
            }
            Systems device = in;
            const DeviceRun run = on_device(device, aliases);
            const std::string name = "MDC " + std::to_string(c.mdc) + (c.empty ? ", empty" : "") +
                                     (aliases ? "" : ", normal image");
            ASSERT_TRUE(run.set_up) << name;
            ASSERT_EQ(run.status, cudaSuccess) << name << ": " << cudaGetErrorName(run.status);
            EXPECT_EQ(difference("AC2", device.ac2, host.ac2), "") << name;
            EXPECT_EQ(difference("IMATRA", device.imatra, host.imatra), "") << name;
            EXPECT_EQ(difference("IMATDA", device.imatda, host.imatda), "") << name;
        }
    }
}

// The exit statuses of first_frequency_empty's process: the launch failed, or
// SOLMAT's state and arrays didn't get to the device.
constexpr int kLaunchFailed = 3;
constexpr int kNotSetUp = 4;

// SOLMAT on a device with 8 directions and the first frequency empty, and then
// the process's exit, after naming how the launch ended: kLaunchFailed where
// it failed, 0 where it completed, as it would by reading the padding before
// IMATDA and IMATRA. It skips the handlers at exit, which would use the CUDA
// context a failed launch broke.
[[noreturn]] void first_frequency_empty() {
    Systems s = systems(8, 40, true, 4251U);
    s.idcmin[0] = 9;
    s.idcmax[0] = -9;
    const DeviceRun run = on_device(s, true);
    if (!run.set_up) {
        std::_Exit(kNotSetUp);
    }
    std::cerr << "SOLMAT on the device: " << cudaGetErrorName(run.status) << "\n";
    std::_Exit(run.status == cudaSuccess ? 0 : kLaunchFailed);
}

// The same in the ring image on threads lanes, naming what the ring took too.
[[noreturn]] void first_frequency_empty_with_a_ring(unsigned int threads) {
    Systems s = systems(8, 40, true, 4251U);
    s.idcmin[0] = 9;
    s.idcmax[0] = -9;
    const RingRun r = in_ring_image(s, threads);
    if (!r.run.set_up) {
        std::_Exit(kNotSetUp);
    }
    std::cerr << "SOLMAT on the device: " << cudaGetErrorName(r.run.status) << "; "
              << described(r.records) << ".\n";
    std::_Exit(r.run.status == cudaSuccess ? 0 : kLaunchFailed);
}

// SOLMAT stops the device before its first read before the arrays, which
// would read the padding: the launch fails, as a trap fails it, not completed
// and not with an illegal address. In the normal image's code MSGERR's call is
// the stop. In the diagnostic image's, with a ring attached, one lane gives
// the message, which the ring takes once and whole, whether a warp or one
// thread runs SOLMAT, and a trap follows.
TEST(DeviceSolmatDeathTest, StopsWhereTheFirstFrequencyStartsBeforeTheArrays) {
    // A fresh process, as the first one may already hold a CUDA context.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(first_frequency_empty(), testing::ExitedWithCode(kLaunchFailed),
                "SOLMAT on the device: cudaErrorLaunchFailure");
    const std::string once =
        "SOLMAT on the device: cudaErrorLaunchFailure; records: 1; message 4: SOLMAT would read "
        "before IMATDA: the first frequency has no direction in the sweep\\.";
    for (const unsigned int threads : {32U, 1U}) {
        EXPECT_EXIT(first_frequency_empty_with_a_ring(threads),
                    testing::ExitedWithCode(kLaunchFailed), once.c_str())
            << threads << " lanes";
    }
}

}  // namespace
}  // namespace barracuda
