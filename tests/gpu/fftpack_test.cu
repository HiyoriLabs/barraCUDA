// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FFTPACK's two-dimensional transforms, CFFT2F and CFFT2B, on a device
// against the same transforms on the host (service/cfft2.hpp). The host
// transforms all the sequences along a dimension at once, as SWAN does, and a
// device's lanes a sequence each, in work space of their own: C and IER must
// come out with the same bits, while WORK, which a device fills in another
// order, isn't compared. The shapes take every kind of pass, radix 2, 3, 4,
// 5 and the general one, the last pass and earlier ones; lengths of 1; and
// first dimensions longer than L, whose extra rows stay as they are. A device
// stops where XERFFT stops the host's program: it traps.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "service/cfft2.hpp"

namespace barracuda {
namespace {

// The lanes that run a transform: a warp. One lane, as slice G's diagnostic
// image runs it, needs lanes() to be blockDim.x (fortran/concurrent.hpp).
constexpr int kLanes = 32;

// n elements on the device, a copy of host's.
template <typename T>
class Device {
public:
    explicit Device(const std::vector<T>& host) : n_(host.size()) {
        EXPECT_EQ(cudaMalloc(&data_, n_ * sizeof(T)), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(data_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                  cudaSuccess);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
    ~Device() { (void)cudaFree(data_); }

    [[nodiscard]] T* get() const { return data_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(n_);
        EXPECT_EQ(cudaMemcpy(host.data(), data_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t n_;
};

// A transform of the first l by m elements of c(ldim, m).
struct Transform {
    bool forward;
    int ldim;
    int l;
    int m;
    int lensav;
    int lenwrk;
};

// Each lane's IER goes to ier[lane].
__global__ void transform_on_device(fortran::Io* io, Transform t, std::complex<double>* c,
                                    const double* wsave, double* work, int* ier) {
    int ier_lane = -1;
    if (t.forward) {
        swan::cfft2f(*io, t.ldim, t.l, t.m, c, wsave, t.lensav, work, t.lenwrk, ier_lane);
    } else {
        swan::cfft2b(*io, t.ldim, t.l, t.m, c, wsave, t.lensav, work, t.lenwrk, ier_lane);
    }
    ier[threadIdx.x] = ier_lane;
}

// INT(LOG(REAL(N,KIND=8))/LOG(2.0D+00)), as FFTPACK sizes its arrays, and the
// smallest LENSAV for transforms of l by m elements.
int int_log2(int n) {
    return static_cast<int>(math::log(static_cast<double>(n)) / math::log(2.0));
}
int lensav_2d(int l, int m) {
    return 2 * l + int_log2(l) + 2 * m + int_log2(m) + 8;
}

std::vector<std::complex<double>> random_complex(std::mt19937& rng, std::size_t size) {
    std::uniform_real_distribution<double> value(-1., 1.);
    std::vector<std::complex<double>> values(size);
    for (std::complex<double>& v : values) {
        v = {value(rng), value(rng)};
    }
    return values;
}

// Where the device's c first differs from the host's, bit for bit, or nothing.
std::string difference(const std::vector<std::complex<double>>& device,
                       const std::vector<std::complex<double>>& host, int ldim) {
    for (std::size_t i = 0; i < host.size(); ++i) {
        for (const int part : {0, 1}) {
            const double d = part == 0 ? device[i].real() : device[i].imag();
            const double h = part == 0 ? host[i].real() : host[i].imag();
            if (std::bit_cast<std::uint64_t>(d) != std::bit_cast<std::uint64_t>(h)) {
                std::ostringstream where;
                where << "C(" << static_cast<int>(i) % ldim + 1 << ", "
                      << static_cast<int>(i) / ldim + 1 << ")'s "
                      << (part == 0 ? "real" : "imaginary") << " part: device " << std::hexfloat
                      << d << ", host " << h;
                return where.str();
            }
        }
    }
    return "";
}

// l by m: the sizes of SWAN's QC model, NCOZ for scattering (8, 10, 12, 14,
// the last the general pass of 7 after 2) and MYD by MXD for surf breaking
// (25 by 25, 27 by 27); mixed factors (24 by 30); general passes before the
// last (49 by 77, 7 by 7 and 7 by 11); and lengths of 1, alone and with more
// sequences than lanes.
const std::vector<std::pair<int, int>> kShapes = {{8, 8},   {10, 10}, {12, 12}, {14, 14}, {24, 30},
                                                  {25, 25}, {27, 27}, {49, 77}, {1, 1},   {1, 14},
                                                  {14, 1},  {1, 40},  {40, 1}};

TEST(DeviceFftpack, TransformsAsTheHost) {
    std::mt19937 rng(5101);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    fortran::Io io;
    for (const auto& [l, m] : kShapes) {
        for (const int extra : {0, 3}) {
            const int ldim = l + extra;
            const int lensav = lensav_2d(l, m);
            const int lenwrk = 2 * l * m;
            std::vector<double> wsave(static_cast<std::size_t>(lensav));
            int ier = -1;
            swan::cfft2i(io, l, m, wsave.data(), lensav, ier);
            ASSERT_EQ(ier, 0);
            const Device<double> wsave_device(wsave);
            for (const bool forward : {true, false}) {
                const Transform t{forward, ldim, l, m, lensav, lenwrk};
                const auto where = testing::Message() << (forward ? "CFFT2F" : "CFFT2B") << ", l "
                                                      << l << ", m " << m << ", ldim " << ldim;
                std::vector<std::complex<double>> c = random_complex(
                    rng, static_cast<std::size_t>(ldim) * static_cast<std::size_t>(m));

                // WORK starts as NaNs on the device, which a value read
                // before it is written would carry into C.
                const Device<std::complex<double>> c_device(c);
                const Device<double> work_device(std::vector<double>(
                    static_cast<std::size_t>(lenwrk), std::numeric_limits<double>::quiet_NaN()));
                const Device<int> ier_device(std::vector<int>(kLanes, -2));
                transform_on_device<<<1, kLanes>>>(&io, t, c_device.get(), wsave_device.get(),
                                                   work_device.get(), ier_device.get());
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << where;

                std::vector<double> work(static_cast<std::size_t>(lenwrk), 0.);
                ier = -1;
                if (forward) {
                    swan::cfft2f(io, ldim, l, m, c.data(), wsave.data(), lensav, work.data(),
                                 lenwrk, ier);
                } else {
                    swan::cfft2b(io, ldim, l, m, c.data(), wsave.data(), lensav, work.data(),
                                 lenwrk, ier);
                }
                EXPECT_EQ(difference(c_device.download(), c, ldim), "") << where;
                EXPECT_EQ(ier_device.download(), std::vector<int>(kLanes, ier)) << where;
            }
        }
    }
}

// A device's transform with ldim < l, which CFFT2F hands to XERFFT, and then
// the process's exit: 3 if the device trapped, so that the launch failed. It
// skips the handlers at exit, which would use the CUDA context the trap
// broke.
[[noreturn]] void transform_with_ldim_too_small() {
    const int l = 12;
    const int m = 10;
    const int lensav = lensav_2d(l, m);
    const int lenwrk = 2 * l * m;
    fortran::Io io;
    std::vector<double> wsave(static_cast<std::size_t>(lensav));
    int ier = -1;
    swan::cfft2i(io, l, m, wsave.data(), lensav, ier);
    const Device<double> wsave_device(wsave);
    const Device<std::complex<double>> c_device(std::vector<std::complex<double>>(
        static_cast<std::size_t>(l) * static_cast<std::size_t>(m)));
    const Device<double> work_device(std::vector<double>(static_cast<std::size_t>(lenwrk)));
    const Device<int> ier_device(std::vector<int>(kLanes, -2));
    transform_on_device<<<1, kLanes>>>(&io, {true, l - 1, l, m, lensav, lenwrk}, c_device.get(),
                                       wsave_device.get(), work_device.get(), ier_device.get());
    std::_Exit(cudaDeviceSynchronize() == cudaSuccess ? 0 : 3);
}

TEST(DeviceFftpackDeathTest, XerfftTraps) {
    // A fresh process, as the first one may already hold a CUDA context.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(transform_with_ldim_too_small(), testing::ExitedWithCode(3), "");
}

}  // namespace
}  // namespace barracuda
