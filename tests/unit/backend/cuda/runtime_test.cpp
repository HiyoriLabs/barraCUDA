// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/runtime.hpp"

#include <gtest/gtest.h>

namespace barracuda::backend::cuda {
namespace {

TEST(CudaRuntime, VersionMatchesTheToolkitThatBuiltIt) {
    EXPECT_EQ(runtime_version(), BARRACUDA_EXPECTED_CUDA_RUNTIME);
}

}  // namespace
}  // namespace barracuda::backend::cuda
