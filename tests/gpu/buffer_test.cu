// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend's device memory and its checks (backend/cuda/buffer.hpp):
// a CUDA call that fails, sizes that overflow 64 bits, and a Buffer of each
// element type that the backend keeps, resized to the size it has, to
// another, and beyond the device, whose allocation then fails as it would on
// a smaller GPU or one that other processes have filled.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "backend/cuda/buffer.hpp"
#include "fortran/array.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "model/sweep_arrays.hpp"
#include "solver/compute_backend.hpp"
#include "solver/saccur.hpp"

namespace barracuda::backend::cuda {
namespace {

constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

// The message of the std::runtime_error that f throws, or "" if it throws
// none.
template <typename F>
std::string thrown(F&& f) {
    try {
        std::forward<F>(f)();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

TEST(Check, NamesTheCallThatFailedAndItsError) {
    EXPECT_EQ(thrown([] { check(cudaSuccess, "cudaMemcpy"); }), "");
    EXPECT_EQ(
        thrown([] { check(cudaErrorInvalidValue, "cudaMemcpy"); }),
        std::string("the CUDA backend: cudaMemcpy: ") + cudaGetErrorString(cudaErrorInvalidValue));
}

// A computation whose arrays' sizes overflow 64 bits can't run on a device.
TEST(Sizes, RefuseAComputationWhoseSizesOverflow) {
    EXPECT_EQ(times(kMax / 2, 2), kMax - 1);
    EXPECT_EQ(plus(kMax - 1, 1), kMax);
    const std::string refusal =
        "the CUDA backend cannot run this computation: its arrays' sizes overflow. Run with "
        "--backend cpu.";
    EXPECT_EQ(thrown([] { (void)times((kMax / 2) + 1, 2); }), refusal);
    EXPECT_EQ(thrown([] { (void)plus(kMax, 1); }), refusal);
}

TEST(Sizes, CountNothingWhereSwansSizeIsNotPositive) {
    EXPECT_EQ(count(7), 7U);
    EXPECT_EQ(count(0), 0U);
    EXPECT_EQ(count(-1), 0U);
}

// Resizes a Buffer of T, which type names: to the size it has, which keeps
// its allocation; to another, which frees that first; and to more bytes than
// the device has, which fails and says how many bytes it asked for, for
// what, and how many were free. The buffer then holds nothing, and can
// allocate again.
template <typename T>
void resize_each_way(const char* type) {
    SCOPED_TRACE(type);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_bytes, &total_bytes), cudaSuccess);
    Buffer<T> buffer("the test's buffer");
    buffer.resize(1);
    T* const first = buffer.get();
    ASSERT_NE(first, nullptr);
    buffer.resize(1);
    EXPECT_EQ(buffer.get(), first);
    buffer.resize(2);
    EXPECT_EQ(buffer.size(), 2U);

    const std::size_t n = (total_bytes / sizeof(T)) + 1;
    const std::string what = thrown([&] { buffer.resize(n); });
    EXPECT_TRUE(what.starts_with("the CUDA backend: cudaMalloc of " +
                                 std::to_string(n * sizeof(T)) +
                                 " bytes for the test's buffer, with "))
        << what;
    EXPECT_TRUE(what.ends_with(std::string(" bytes free: ") +
                               cudaGetErrorString(cudaErrorMemoryAllocation)))
        << what;
    // The failed allocation stays the runtime's last error, which a later
    // check of a launch would otherwise take for its own.
    EXPECT_EQ(cudaGetLastError(), cudaErrorMemoryAllocation);
    EXPECT_EQ(buffer.size(), 0U);
    EXPECT_EQ(buffer.get(), nullptr);

    buffer.resize(1);
    EXPECT_EQ(buffer.size(), 1U);
    EXPECT_NE(buffer.get(), nullptr);
}

// Every element type of the backend's buffers but cuda_backend.cu's DiaSet,
// which only that file can name.
TEST(Buffer, ResizesEachElementTypeOfTheBackend) {
    resize_each_way<bool>("bool");
    resize_each_way<int>("int");
    resize_each_way<unsigned int>("unsigned int");
    resize_each_way<unsigned char>("unsigned char");
    resize_each_way<std::size_t>("std::size_t");
    resize_each_way<float>("float");
    resize_each_way<double>("double");
    resize_each_way<std::byte>("std::byte");
    resize_each_way<std::complex<float>>("std::complex<float>");
    resize_each_way<std::complex<double>>("std::complex<double>");
    resize_each_way<fortran::Fixed<int, model::Swcomm3::micmax>>("fortran::Fixed<int, MICMAX>");
    resize_each_way<model::Geomtype>("model::Geomtype");
    resize_each_way<model::ObstacleView>("model::ObstacleView");
    resize_each_way<model::Swcomm3>("model::Swcomm3");
    resize_each_way<model::Sweep>("model::Sweep");
    resize_each_way<swan::SaccurSums>("swan::SaccurSums");
    resize_each_way<swan::SweepPoint>("swan::SweepPoint");
}

// SACCUR's sums go to the device and come back whole.
TEST(Buffer, UploadsSaccursSumsWhole) {
    const swan::SaccurSums sums{.hsmn2 = 1.5F, .smn2 = 0.25F, .nindx = 7};
    Buffer<swan::SaccurSums> buffer("SACCUR's sums");
    buffer.upload(&sums, 1);
    ASSERT_EQ(buffer.size(), 1U);
    swan::SaccurSums back;
    buffer.download(&back);
    EXPECT_EQ(back.hsmn2, sums.hsmn2);
    EXPECT_EQ(back.smn2, sums.smn2);
    EXPECT_EQ(back.nindx, sums.nindx);
}

}  // namespace
}  // namespace barracuda::backend::cuda
