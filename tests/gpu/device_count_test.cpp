// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <gtest/gtest.h>

#include "backend/cuda/runtime.hpp"

namespace barracuda::backend::cuda {
namespace {

// These tests run only on a host with a GPU, which bcuda must find there.
TEST(CudaRuntime, FindsTheGpu) {
    EXPECT_GT(device_count(), 0);
}

}  // namespace
}  // namespace barracuda::backend::cuda
