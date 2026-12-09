// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Checks that device code keeps the parity flags: each operation rounds
// separately (--fmad=false, and -fma=0 at the device link), division rounds
// correctly (-prec-div=true) and subnormals survive (-ftz=false). Each case
// has an exact answer that a fused multiply-add, a reassociated sum, an
// approximate division or a flush to zero changes. The cross-unit cases take
// one operation from parity_flags_ops.cu, so that only the device link's
// optimiser sees it beside the operation it feeds.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <bit>
#include <cstdint>

#include "gpu/parity_flags_ops.hpp"

namespace {

namespace ops = barracuda::parity_flags;

template <typename T>
struct Case {
    T x;
    T y;
    T z;
};

template <typename T>
__host__ __device__ T multiply_add(Case<T> c) {
    return c.x * c.y + c.z;
}

struct Results {
    float single_precision;
    double double_precision;
    float subnormal;
    float single_precision_across_units;
    double double_precision_across_units;
    float subnormal_across_units;
    float sum_across_units;
    float quotient_across_units;
};

struct Cases {
    // (1 + 2^-23)^2 rounds to 1 + 2^-22, so the sum is exactly 0. A fused
    // multiply-add keeps the 2^-46 term instead.
    Case<float> single_precision{1.0f + 0x1p-23f, 1.0f + 0x1p-23f, -(1.0f + 0x1p-22f)};
    // The same in double precision, where fusing leaves 2^-104.
    Case<double> double_precision{1.0 + 0x1p-52, 1.0 + 0x1p-52, -(1.0 + 0x1p-51)};
    // 1e-40 is below the smallest normal float, so flushing gives 0.
    Case<float> subnormal{1e-30f, 1e-10f, 0.0f};
    // A subnormal times 2^10 is a subnormal, which flushing makes 0.
    Case<float> subnormal_input{0x1p-140f, 0x1p10f, 0.0f};
    // 1 + 2^24 rounds to 2^24, so (1 + 2^24) - 2^24 is 0, and 1 reassociated.
    Case<float> sum{1.0f, 0x1p24f, 0.0f};
    // The approximate divisions, div.full.f32 and div.approx.f32, give
    // 0x1.6cdbaep-1 here.
    Case<float> quotient{0x1.002542p+0f, 0x1.6771fap+0f, 0.0f};
};

__host__ __device__ Results evaluate(const Cases& c) {
    return {
        multiply_add(c.single_precision),
        multiply_add(c.double_precision),
        multiply_add(c.subnormal),
        ops::multiply(c.single_precision.x, c.single_precision.y) + c.single_precision.z,
        ops::multiply(c.double_precision.x, c.double_precision.y) + c.double_precision.z,
        ops::multiply(c.subnormal_input.x, c.subnormal_input.y) + c.subnormal_input.z,
        ops::add(c.sum.x, c.sum.y) - c.sum.y,
        ops::divide(c.quotient.x, c.quotient.y),
    };
}

// The cases arrive as a kernel argument, so the compiler cannot fold them.
__global__ void evaluate_kernel(Cases cases, Results* results) {
    *results = evaluate(cases);
}

::testing::AssertionResult succeeded(cudaError_t status) {
    if (status == cudaSuccess) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << cudaGetErrorString(status);
}

// Bits, since +0 and -0 compare equal.
std::uint32_t bits(float x) {
    return std::bit_cast<std::uint32_t>(x);
}

std::uint64_t bits(double x) {
    return std::bit_cast<std::uint64_t>(x);
}

class ParityFlags : public ::testing::Test {
protected:
    void SetUp() override {
        Results* device = nullptr;
        ASSERT_TRUE(succeeded(cudaMalloc(&device, sizeof(Results))));
        evaluate_kernel<<<1, 1>>>(cases_, device);
        ASSERT_TRUE(succeeded(cudaGetLastError()));
        ASSERT_TRUE(
            succeeded(cudaMemcpy(&on_device_, device, sizeof(Results), cudaMemcpyDeviceToHost)));
        ASSERT_TRUE(succeeded(cudaFree(device)));
    }

    const Cases cases_{};
    const Results on_host_ = evaluate(cases_);
    Results on_device_{};
};

TEST_F(ParityFlags, DeviceRoundsEachOperationLikeTheHost) {
    EXPECT_EQ(bits(on_host_.single_precision), bits(0.0f));
    EXPECT_EQ(bits(on_host_.double_precision), bits(0.0));
    EXPECT_NE(on_host_.subnormal, 0.0f);
    EXPECT_EQ(bits(on_device_.single_precision), bits(on_host_.single_precision));
    EXPECT_EQ(bits(on_device_.double_precision), bits(on_host_.double_precision));
    EXPECT_EQ(bits(on_device_.subnormal), bits(on_host_.subnormal));
}

TEST_F(ParityFlags, DeviceLinkKeepsOperationsFromOtherUnitsApart) {
    EXPECT_EQ(bits(on_host_.single_precision_across_units), bits(0.0f));
    EXPECT_EQ(bits(on_host_.double_precision_across_units), bits(0.0));
    EXPECT_EQ(bits(on_host_.subnormal_across_units), bits(0x1p-130f));
    EXPECT_EQ(bits(on_host_.sum_across_units), bits(0.0f));
    EXPECT_EQ(bits(on_host_.quotient_across_units), bits(0x1.6cdbbp-1f));
    EXPECT_EQ(bits(on_device_.single_precision_across_units),
              bits(on_host_.single_precision_across_units));
    EXPECT_EQ(bits(on_device_.double_precision_across_units),
              bits(on_host_.double_precision_across_units));
    EXPECT_EQ(bits(on_device_.subnormal_across_units), bits(on_host_.subnormal_across_units));
    EXPECT_EQ(bits(on_device_.sum_across_units), bits(on_host_.sum_across_units));
    EXPECT_EQ(bits(on_device_.quotient_across_units), bits(on_host_.quotient_across_units));
}

}  // namespace
