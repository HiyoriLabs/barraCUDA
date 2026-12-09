// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBIDW on a device (physics/swbidw.hpp): where SWAN reads outside the
// routine's tables, at a bottom slope or a peak period of exactly the last
// node of its table, 0.5 or 12 s, the device stops; next to them it gives the
// host's biphase. A device that stops is lost to its process, so each stop
// runs in a process of its own.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "physics/swbidw.hpp"

namespace barracuda::swan {
namespace {

// A point with one direction, along x, and one frequency, 1 rad/s, so that
// its peak period is PI2, here period, and whose bottom rises by slope to
// its neighbour in x, a unit distance upwind: its slope in the mean wave
// direction is slope.
struct Point {
    Point(float slope, float period) : botlv{0.F, slope, 0.F} {
        auto& c3 = m->swcomm3;
        c3.mdc = 1;
        c3.msc = 1;
        c3.mcgrd = 3;
        c3.kcgrd(1) = 1;
        c3.kcgrd(2) = 2;
        c3.kcgrd(3) = 3;
        c3.pi = 3.14159265F;
        c3.pi2 = period;
        rdx[0] = 1.F;
    }

    std::unique_ptr<model::Modules> m = std::make_unique<model::Modules>();
    std::vector<float> ac2 = {1.F, 0.F, 0.F};
    std::vector<float> spcsig = {1.F};
    std::vector<float> rdx = std::vector<float>(model::Swcomm3::micmax);
    std::vector<float> rdy = std::vector<float>(model::Swcomm3::micmax);
    std::vector<float> botlv;
    std::vector<float> ecos = {1.F};
    std::vector<float> esin = {0.F};
};

__global__ void biphase(model::Sweep* m, fortran::Io* io, float* bip, const float* ac2,
                        const float* spcsig, const float* rdx, const float* rdy, const float* botlv,
                        const float* ecos, const float* esin) {
    swbidw(*m, *io, *bip, ac2, spcsig, rdx, rdy, botlv, ecos, esin);
}

// Copies of host arrays on the device, freed with it.
class DeviceCopies {
public:
    DeviceCopies() = default;
    DeviceCopies(const DeviceCopies&) = delete;
    DeviceCopies& operator=(const DeviceCopies&) = delete;
    DeviceCopies(DeviceCopies&&) = delete;
    DeviceCopies& operator=(DeviceCopies&&) = delete;
    ~DeviceCopies() {
        for (void* p : pointers_) {
            (void)cudaFree(p);
        }
    }

    template <typename T>
    T* of(const T* host, std::size_t n) {
        T* device = nullptr;
        EXPECT_EQ(cudaMalloc(&device, n * sizeof(T)), cudaSuccess);
        pointers_.push_back(device);
        EXPECT_EQ(cudaMemcpy(device, host, n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
        return device;
    }
    template <typename T>
    T* of(const std::vector<T>& host) {
        return of(host.data(), host.size());
    }

private:
    std::vector<void*> pointers_;
};

// SWBIDW at p on one device thread: how the run ended, and the biphase.
struct DeviceRun {
    cudaError_t status = cudaSuccess;
    float bip = 0.F;
};

DeviceRun on_device(const Point& p) {
    model::Sweep sweep;
    model::load(sweep, *p.m);
    sweep.host = nullptr;
    // A device writes nothing to io: its address only passes through.
    fortran::Io io;
    DeviceCopies d;
    const float zero = 0.F;
    float* bip = d.of(&zero, 1);
    biphase<<<1, 1>>>(d.of(&sweep, 1), &io, bip, d.of(p.ac2), d.of(p.spcsig), d.of(p.rdx),
                      d.of(p.rdy), d.of(p.botlv), d.of(p.ecos), d.of(p.esin));
    DeviceRun run;
    run.status = cudaDeviceSynchronize();
    if (run.status == cudaSuccess) {
        EXPECT_EQ(cudaMemcpy(&run.bip, bip, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    }
    return run;
}

float on_host(const Point& p) {
    fortran::Io io;
    float bip = 0.F;
    swbidw(*p.m, io, bip, p.ac2.data(), p.spcsig.data(), p.rdx.data(), p.rdy.data(), p.botlv.data(),
           p.ecos.data(), p.esin.data());
    return bip;
}

// The exit status of a process whose device stopped.
constexpr int kStopped = 3;

[[noreturn]] void exit_as_the_device_ends(const Point& p) {
    std::exit(on_device(p).status == cudaSuccess ? 0 : kStopped);
}

TEST(SwbidwDeathTest, StopsOnADeviceAtTheLastNodeOfEitherTable) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(exit_as_the_device_ends(Point(0.5F, 8.F)), testing::ExitedWithCode(kStopped), "");
    EXPECT_EXIT(exit_as_the_device_ends(Point(0.1F, 12.F)), testing::ExitedWithCode(kStopped), "");
}

TEST(Swbidw, GivesTheHostsBiphaseOnADeviceNextToTheLastNodes) {
    for (const auto& [slope, period] :
         {std::pair{std::nextafter(0.5F, 0.F), std::nextafter(12.F, 0.F)},
          std::pair{std::nextafter(0.5F, 1.F), std::nextafter(12.F, 13.F)}}) {
        const Point p(slope, period);
        const DeviceRun run = on_device(p);
        ASSERT_EQ(run.status, cudaSuccess) << cudaGetErrorString(run.status);
        const float host = on_host(p);
        EXPECT_NE(host, 0.F) << "slope " << slope << ", period " << period;
        EXPECT_EQ(std::memcmp(&run.bip, &host, sizeof(float)), 0)
            << "slope " << slope << ", period " << period << ": device " << run.bip << ", host "
            << host;
    }
}

}  // namespace
}  // namespace barracuda::swan
