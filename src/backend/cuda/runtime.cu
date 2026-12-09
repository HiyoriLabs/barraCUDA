// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/runtime.hpp"

#include <cuda_runtime.h>

namespace barracuda::backend::cuda {

std::string runtime_version() {
    int version = 0;
    // This call fails only for a null pointer.
    cudaRuntimeGetVersion(&version);
    // CUDA encodes major.minor as 1000 * major + 10 * minor.
    return std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
}

int device_count() {
    int count = 0;
    // The call fails without a driver or a device.
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

}  // namespace barracuda::backend::cuda
